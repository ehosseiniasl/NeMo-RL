# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Move whole micro-batches between MIMO LLM replicas to balance their encoder cost.

A micro-batch moves from encoder rank (i, k) to encoder rank (j, k) only. The
image assignment depends only on the micro-batch, so both ranks hold the same
images. The control data goes over gloo, so it does not synchronize the GPU.
"""

from __future__ import annotations

import io
import math
import pickle
from typing import Any

import torch
import torch.distributed as dist

from nemo_rl.data.energon.mimo_image_split import (
    FAILED_IMAGE_DOCUMENTS_KEY,
    SLOWEST_ENCODER_RANK_COST_KEY,
    assign_microbatches_to_replicas,
)
from nemo_rl.distributed.batched_data_dict import BatchedDataDict

# Tensor bytes start at multiples of this, so the receiver views them in place.
_ALIGN = 16


def _aligned_size(nbytes: int) -> int:
    return -(-nbytes // _ALIGN) * _ALIGN


class _TensorRefPickler(pickle.Pickler):
    """Pickle tensors as (byte offset, dtype, shape): pickling their bytes is slow."""

    def __init__(self, file: io.BytesIO) -> None:
        super().__init__(file)
        self.tensors: list[torch.Tensor] = []
        self.tensor_bytes_size = 0

    def persistent_id(
        self, obj: Any
    ) -> tuple[int, torch.dtype, tuple[int, ...]] | None:
        if not torch.is_tensor(obj):
            return None
        reference = (self.tensor_bytes_size, obj.dtype, tuple(obj.shape))
        self.tensors.append(obj.contiguous())
        self.tensor_bytes_size += _aligned_size(obj.numel() * obj.element_size())
        return reference


def _to_bytes(obj: Any) -> list[torch.Tensor]:
    """Return ``obj`` as uint8 pieces: pickle size, pickle, then tensor data."""
    file = io.BytesIO()
    pickler = _TensorRefPickler(file)
    pickler.dump(obj)
    skeleton = torch.frombuffer(bytearray(file.getbuffer()), dtype=torch.uint8)
    pieces = [torch.tensor([skeleton.numel()]).view(torch.uint8), skeleton]
    pieces += [tensor.reshape(-1).view(torch.uint8) for tensor in pickler.tensors]
    return [
        piece_or_padding
        for piece in pieces
        for piece_or_padding in (piece, piece.new_zeros(-piece.numel() % _ALIGN))
    ]


def _from_bytes(data: torch.Tensor) -> Any:
    """Invert :func:`_to_bytes`; the tensors are views of ``data``."""
    skeleton_size = int(data[:8].view(torch.long))
    tensor_bytes = data[_ALIGN + _aligned_size(skeleton_size) :]

    def tensor_view(
        reference: tuple[int, torch.dtype, tuple[int, ...]],
    ) -> torch.Tensor:
        offset, dtype, shape = reference
        nbytes = math.prod(shape) * dtype.itemsize
        return tensor_bytes[offset : offset + nbytes].view(dtype).view(shape)

    unpickler = pickle.Unpickler(
        io.BytesIO(data[_ALIGN : _ALIGN + skeleton_size].numpy().tobytes())
    )
    unpickler.persistent_load = tensor_view  # type: ignore[method-assign]
    return unpickler.load()


def _mask_failed_documents(
    batch: BatchedDataDict, failed_documents: list[set[int]]
) -> None:
    """Set token_mask to 0 over the failed documents of each micro-batch.

    The image embeddings of a document feed only its own tokens, so the document
    adds no LM loss and no LM gradient. The MoE router loss still sees its tokens.
    """
    for row, documents in enumerate(failed_documents):
        if not documents:
            continue
        # Document d fills [cu_seqlens_padded[d], cu_seqlens_padded[d + 1]).
        boundaries = batch["cu_seqlens_padded"].slice([row]).as_tensor().tolist()
        for d in documents:
            batch["token_mask"][row, boundaries[d] : boundaries[d + 1]] = 0
        # Apply the packing rule again (no loss token: sample_mask 0).
        batch["sample_mask"][row] = float(batch["token_mask"][row].any())


def _send_and_receive(
    sends: list[tuple[int, list[torch.Tensor]]],
    receives: list[tuple[int, int]],
    group: dist.ProcessGroup,
) -> list[torch.Tensor]:
    """Send uint8 pieces to peers and receive bytes from peers on ``group``.

    ``sends``: (global peer rank, pieces); ``receives``: (global peer rank, byte
    count). Returns the received bytes on the host. On NCCL (only tests use it now:
    SFT passes gloo), only a rank that receives synchronizes its stream, once.
    """
    on_gpu = dist.get_backend(group) == "nccl"
    device = torch.device("cuda", torch.cuda.current_device()) if on_gpu else None
    operations = []
    if sends:
        send_sizes = [sum(piece.numel() for piece in pieces) for _, pieces in sends]
        staged = torch.empty(sum(send_sizes), dtype=torch.uint8, pin_memory=on_gpu)
        torch.cat([piece for _, pieces in sends for piece in pieces], out=staged)
        send_bytes = staged.to(device, non_blocking=True) if on_gpu else staged
        operations += [
            dist.P2POp(dist.isend, data, peer, group)
            for (peer, _), data in zip(sends, send_bytes.split(send_sizes))
        ]
    recv_sizes = [size for _, size in receives]
    recv_bytes = torch.empty(sum(recv_sizes), dtype=torch.uint8, device=device)
    operations += [
        dist.P2POp(dist.irecv, data, peer, group)
        for (peer, _), data in zip(receives, recv_bytes.split(recv_sizes))
    ]
    for work in dist.batch_isend_irecv(operations):
        work.wait()
    if on_gpu and receives:
        received = torch.empty(recv_bytes.numel(), dtype=torch.uint8, pin_memory=True)
        received.copy_(recv_bytes, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        recv_bytes = received
    return list(recv_bytes.split(recv_sizes))


def balance_microbatches_across_replicas(
    batch: BatchedDataDict | None,
    *,
    control_group: dist.ProcessGroup,
    data_group: dist.ProcessGroup,
    num_encoder_ranks: int,
    pad_token_id: int,
    load_error: Exception | None = None,
) -> BatchedDataDict:
    """Return the micro-batches of this encoder rank's LLM replica, in train order.

    ``batch`` holds one row per micro-batch. This function pops the micro-batch
    costs (``SLOWEST_ENCODER_RANK_COST_KEY``) and failed documents
    (``FAILED_IMAGE_DOCUMENTS_KEY``), and masks the failed documents.

    ``control_group`` is a gloo group of the encoder ranks of all LLM replicas,
    replica major. ``data_group`` carries the packs; SFT passes the same gloo group
    (a NCCL group would first need one collective of its own). Every rank of
    ``control_group`` calls this function, also with one LLM replica, because the
    encoder ranks of a replica share failures.

    A rank that failed to load passes ``load_error`` and no batch. It joins the
    gather, then raises ``load_error``; the other ranks raise a RuntimeError.
    """
    replica, encoder_rank = divmod(control_group.rank(), num_encoder_ranks)
    rows: list[BatchedDataDict] = []
    payloads: list[list[torch.Tensor]] = []
    report: dict[str, list[Any]] | None = None  # None: the load failed.
    if load_error is None:
        assert batch is not None
        # Do all work that can fail before the gather: an error after it would
        # stop this rank alone and hang the others in the move.
        try:
            costs = batch.pop(SLOWEST_ENCODER_RANK_COST_KEY).tolist()
            failed_documents = batch.pop(FAILED_IMAGE_DOCUMENTS_KEY)
            if control_group.size() > num_encoder_ranks:
                # Serialize now, so that the gather holds the byte sizes.
                rows = [batch.select_indices([slot]) for slot in range(batch.size)]
                payloads = [_to_bytes(row) for row in rows]
            report = {
                "costs": costs,
                "failed_documents": failed_documents,
                "payload_sizes": [sum(piece.numel() for piece in p) for p in payloads],
            }
        except Exception as error:
            load_error = error
    reports: list[Any] = [None] * control_group.size()
    dist.all_gather_object(reports, report, group=control_group)
    if load_error is not None:
        raise load_error
    failed_ranks = [
        dist.get_global_rank(control_group, rank)
        for rank, other in enumerate(reports)
        if other is None
    ]
    if failed_ranks:
        raise RuntimeError(
            f"Encoder ranks {failed_ranks} failed to load their train batch (see "
            "their errors). This encoder rank stops too, so that no rank waits in "
            "the next collective."
        )
    assert batch is not None
    # The encoder ranks of a replica hold the same micro-batches: use the first.
    assignment = assign_microbatches_to_replicas(
        [other["costs"] for other in reports[::num_encoder_ranks]]
    )
    train_order = assignment[replica]

    def partner(other_replica: int) -> int:
        """Return the rank of encoder rank (other_replica, k) in ``control_group``."""
        return other_replica * num_encoder_ranks + encoder_rank

    # Both ranks of a pair list their micro-batches in train order.
    sends, receives = [], {}
    for destination, microbatches in enumerate(assignment):
        slots = [slot for source, slot in microbatches if source == replica]
        if destination != replica and slots:
            pieces = [piece for slot in slots for piece in payloads[slot]]
            sends.append(
                (dist.get_global_rank(control_group, partner(destination)), pieces)
            )
    for source, slot in train_order:
        if source != replica:
            sizes = reports[partner(source)]["payload_sizes"]
            receives.setdefault(source, []).append(sizes[slot])
    if not sends and not receives:
        balanced = batch.select_indices([slot for _, slot in train_order])
    else:
        received = _send_and_receive(
            sends,
            [
                (dist.get_global_rank(control_group, partner(source)), sum(sizes))
                for source, sizes in receives.items()
            ],
            data_group,
        )
        rows_from_replica = {
            source: iter([_from_bytes(row) for row in data.split(sizes)])
            for (source, sizes), data in zip(receives.items(), received)
        }
        balanced = BatchedDataDict.from_batches(
            [
                rows[slot] if source == replica else next(rows_from_replica[source])
                for source, slot in train_order
            ],
            pad_value_dict={"input_ids": pad_token_id},
            allow_missing_packed_tensors=True,
        )
    # Mask after the move: a moved micro-batch gets the failures of all encoder
    # ranks of its source replica.
    _mask_failed_documents(
        balanced,
        [
            {
                document
                for other in reports[source * num_encoder_ranks :][:num_encoder_ranks]
                for document in other["failed_documents"][slot]
            }
            for source, slot in train_order
        ],
    )
    return balanced


__all__ = ["balance_microbatches_across_replicas"]
