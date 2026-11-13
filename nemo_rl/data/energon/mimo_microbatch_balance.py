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
The optional look-ahead balance plans several updates (a block) at once.
"""

from __future__ import annotations

import functools
import io
import math
import pickle
from collections.abc import Callable, Sequence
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
    for work in dist.batch_isend_irecv(operations) if operations else []:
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
    reports = _gather_reports(report, group=control_group, load_error=load_error)
    assert batch is not None
    # The encoder ranks of a replica hold the same micro-batches: use the first.
    assignment = assign_microbatches_to_replicas(
        [other["costs"] for other in reports[::num_encoder_ranks]]
    )
    return _move_microbatches(
        assignment,
        batch=batch,
        rows=rows,
        payloads=payloads,
        reports=reports,
        control_group=control_group,
        data_group=data_group,
        num_encoder_ranks=num_encoder_ranks,
        pad_token_id=pad_token_id,
    )


def _gather_reports(
    report: dict[str, list[Any]] | None,
    *,
    group: dist.ProcessGroup,
    load_error: Exception | None,
) -> list[Any]:
    """All-gather the report of each rank of ``group``; stop if a load failed."""
    reports: list[Any] = [None] * group.size()
    dist.all_gather_object(reports, report, group=group)
    if load_error is not None:
        raise load_error
    failed_ranks = [
        dist.get_global_rank(group, rank)
        for rank, other in enumerate(reports)
        if other is None
    ]
    if failed_ranks:
        raise RuntimeError(
            f"Encoder ranks {failed_ranks} failed to load their train batch (see "
            "their errors). This encoder rank stops too, so that no rank waits in "
            "the next collective."
        )
    return reports


def _move_microbatches(
    assignment: list[list[tuple[int, int]]],
    *,
    batch: BatchedDataDict | None,
    rows: list[BatchedDataDict],
    payloads: list[list[torch.Tensor]],
    reports: list[Any],
    control_group: dist.ProcessGroup,
    data_group: dist.ProcessGroup,
    num_encoder_ranks: int,
    pad_token_id: int,
) -> BatchedDataDict:
    """Move the micro-batches of ``assignment``; return this replica's, in train order.

    ``assignment[replica]`` lists the micro-batches of that LLM replica as
    (source replica, slot), in train order. ``rows``, ``payloads`` and the
    reports' lists are indexed by slot. ``batch`` None (a look-ahead block):
    build the batch from ``rows``.
    """
    replica, encoder_rank = divmod(control_group.rank(), num_encoder_ranks)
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
    if batch is not None and not sends and not receives:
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


def plan_lookahead_block(
    llm_costs: Sequence[float],
    encoder_costs: Sequence[int],
    source_replicas: Sequence[int],
    num_updates: int,
    num_replicas: int,
    *,
    encoder_tokens: float,
) -> list[list[list[int]]]:
    """Return plan[update][replica]: micro-batch indices in train order.

    The heaviest micro-batches of all replicas train in the same updates: the
    micro-batches are sorted by cost and cut into one band per update, where each
    goes to the lane of lowest cost so far. The lane ends are the micro-batches of
    lowest encoder cost. A lane trains by encoder cost up, the lowest last.
    """
    count = len(llm_costs)
    lanes = num_updates * num_replicas
    per_lane, rest = divmod(count, lanes)
    assert per_lane and not rest, f"{count} micro-batches do not fill {lanes} lanes"
    # About one micro-batch of a lane shows its encoder time (first forward, last
    # backward), so a micro-batch weighs 1 / per_lane of its encoder cost.
    cost = [
        llm + encoder_tokens / per_lane * encoder
        for llm, encoder in zip(llm_costs, encoder_costs, strict=True)
    ]
    by_encoder = sorted(
        range(count), key=lambda i: (encoder_costs[i], -llm_costs[i], i)
    )
    ends = sorted(by_encoder[:lanes], key=lambda i: (-cost[i], i))
    others = sorted(by_encoder[lanes:], key=lambda i: (-cost[i], i))
    band = num_replicas * (per_lane - 1)
    plan = []
    for update in range(num_updates):
        update_lanes = [[i] for i in ends[update * num_replicas :][:num_replicas]]
        loads = [cost[lane[0]] for lane in update_lanes]
        for i in others[update * band :][:band]:
            target = min(
                (j for j in range(num_replicas) if len(update_lanes[j]) < per_lane),
                key=lambda j: (loads[j], j),
            )
            update_lanes[target].append(i)
            loads[target] += cost[i]
        row: list[list[int]] = [[] for _ in range(num_replicas)]
        free = list(range(num_replicas))
        for lane in update_lanes:
            # The free replica that loaded most of the lane: fewer moved bytes.
            replica = max(
                free, key=lambda r: sum(source_replicas[i] == r for i in lane)
            )
            free.remove(replica)
            by_cost = sorted(lane, key=lambda i: (encoder_costs[i], i))
            # The heaviest encoder backward then overlaps the last LLM micro-batch.
            row[replica] = by_cost[1:] + by_cost[:1]
        plan.append(row)
    return plan


def balance_lookahead_block(
    batches: list[BatchedDataDict],
    *,
    group: dist.ProcessGroup,
    num_encoder_ranks: int,
    pad_token_id: int,
    attention_tokens: int,
    encoder_tokens: float,
    load_error: Exception | None = None,
) -> list[Callable[[], BatchedDataDict]]:
    """Plan the micro-batches of several updates (a block) over all LLM replicas.

    ``batches`` holds the loaded batch of each update; ``attention_tokens`` and
    ``encoder_tokens`` weigh the cost of a micro-batch (``MIMOSFTConfig``
    ``lookahead_*``); the other arguments are as in
    :func:`balance_microbatches_across_replicas` (``group`` is both groups).
    Returns one call per update that moves and returns its micro-batches; the
    slot of a micro-batch is its row in the block's batches.
    """
    rows: list[BatchedDataDict] = []
    payloads: list[list[torch.Tensor]] = []
    report: dict[str, list[Any]] | None = None  # None: the load failed.
    if load_error is None:
        try:  # all work that can fail runs before the gather
            costs, failed_documents, llm_costs = [], [], []
            for batch in batches:
                costs += batch.pop(SLOWEST_ENCODER_RANK_COST_KEY).tolist()
                failed_documents += batch.pop(FAILED_IMAGE_DOCUMENTS_KEY)
                width = batch["input_ids"].shape[1]
                for slot in range(batch.size):
                    row = batch.slice(slot, slot + 1)  # views, no copy
                    # Cut to the row's length, so that an update is as wide as its
                    # longest row, as a loaded batch is: the step pads all replicas
                    # to the longest row of the update and rejects a wider batch.
                    length = int(row["input_lengths"][0])
                    for key, value in row.items():
                        if torch.is_tensor(value) and value.shape[1:2] == (width,):
                            row[key] = value[:, :length]
                    rows.append(row)
                    lengths = row["cu_seqlens"].as_tensor().diff().tolist()
                    llm_costs.append(
                        sum(lengths) + sum(n * n for n in lengths) / attention_tokens
                    )
            payloads = [_to_bytes(row) for row in rows]
            report = {
                "costs": costs,
                "failed_documents": failed_documents,
                "llm_costs": llm_costs,
                "payload_sizes": [sum(piece.numel() for piece in p) for p in payloads],
            }
        except Exception as error:
            load_error = error
    reports = _gather_reports(report, group=group, load_error=load_error)
    # The encoder ranks of a replica hold the same micro-batches: use the first.
    first = reports[::num_encoder_ranks]
    microbatches = [
        (replica, slot)
        for replica, other in enumerate(first)
        for slot in range(len(other["costs"]))
    ]
    # Every rank plans from the same reports, so all get the same plan (or error).
    plan = plan_lookahead_block(
        [cost for other in first for cost in other["llm_costs"]],
        [cost for other in first for cost in other["costs"]],
        [replica for replica, _ in microbatches],
        len(batches),
        len(first),
        encoder_tokens=encoder_tokens,
    )
    return [
        functools.partial(
            _move_microbatches,
            [[microbatches[i] for i in lane] for lane in update],
            batch=None,
            rows=rows,
            payloads=payloads,
            reports=reports,
            control_group=group,
            data_group=group,
            num_encoder_ranks=num_encoder_ranks,
            pad_token_id=pad_token_id,
        )
        for update in plan
    ]


__all__ = ["balance_lookahead_block", "balance_microbatches_across_replicas"]
