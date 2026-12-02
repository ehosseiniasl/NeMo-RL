# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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
"""Column-level helpers above :class:`DataPlaneClient`.

These helpers use :func:`fetch_columns` / :meth:`put_samples` to operate
on **columns** (named fields) of a partition — not on the
driver process specifically. The driver uses them to fetch a slice and
materialize / write deltas back; worker-side dispatches use the
equivalents on ``AbstractPolicyWorker`` (``self._fetch(meta)`` /
``self._write_back``).

  * :func:`read_columns` — ``fetch_columns → materialize`` (decode jagged
    + object-array fields into a :class:`BatchedDataDict`).
  * :func:`write_columns` — pack-to-wire + ``put_samples`` for deltas
    against an existing :class:`KVBatchMeta`.
  * :func:`kv_first_write` — pack-to-wire + ``put_samples`` for the
    rollout-actor's first put of a partition. Returns a new
    :class:`KVBatchMeta`.
"""

from typing import Any, Sequence

import numpy as np
import torch
from tensordict import TensorDict

from nemo_rl.data.llm_message_utils import attach_message_log_view
from nemo_rl.data.multimodal_utils import (
    MEDIA_OWNER_TAG,
    PACKED_MULTIMODAL_FIELDS,
    PER_TOKEN_MULTIMODAL_FIELDS,
    PackedTensor,
    image_counts_by_row,
    reassemble_packed_multimodal,
    row_shapes_key,
)
from nemo_rl.data_plane.codec import materialize, pack_jagged_fields
from nemo_rl.data_plane.interfaces import (
    MEDIA_TOKEN_VALIDITY_MASK_FIELD,
    MEDIA_TOKEN_VALIDITY_PRESENT_TAG,
    DataPlaneClient,
    KVBatchMeta,
)
from nemo_rl.data_plane.schema import (
    GLOBAL_FORWARD_PAD_SEQLEN,
    INVALID_TOOL_CALL_MASK,
    MALFORMED_THINKING_MASK,
    OPD_FULL_FIELDS,
    SAMPLER_TOPK_FIELDS,
    Layout,
)
from nemo_rl.distributed.batched_data_dict import BatchedDataDict

# Fields the codec packs jagged via ``pack_per_token_field``. Rest go
# through ``.detach().contiguous()``. Add per-token fields here — no
# separate structural check is needed because the codec's binary
# dispatch (Tensor | ndarray[object]) errors loudly on unknown types.
_TEXT_TOKEN_ALIGNED_FIELDS = frozenset(
    {
        "input_ids",
        "generation_logprobs",
        "prev_logprobs",
        "reference_policy_logprobs",
        "teacher_reference_logprobs",
        *OPD_FULL_FIELDS,
        "advantages",
        "returns",
        "values",
        "token_mask",
        "sample_mask",
        "routed_experts",
        *SAMPLER_TOPK_FIELDS,
        INVALID_TOOL_CALL_MASK,
        MALFORMED_THINKING_MASK,
    }
)

# Per-token multimodal type maps are sequence-aligned too, so they pack the
# same way. Unioned from the registry rather than re-listed, so a new
# per-token modality cannot be added there and silently forgotten here.
TOKEN_ALIGNED_FIELDS = _TEXT_TOKEN_ALIGNED_FIELDS | PER_TOKEN_MULTIMODAL_FIELDS


def round_up(value: int, multiple: int) -> int:
    """Smallest ``multiple``-aligned int ≥ ``value`` (no-op when ``multiple <= 1``)."""
    if multiple <= 1:
        return value
    return ((value + multiple - 1) // multiple) * multiple


def fetch_columns(
    dp_client: DataPlaneClient,
    meta: KVBatchMeta,
    select_fields: Sequence[str] | None,
) -> tuple[TensorDict, dict[str, PackedTensor]]:
    """Fetch wire columns and decode compact shared media in requested row order.

    Packed fields are fetched only for rows with media geometry. Shared owners
    are fetched once, including owners outside the requested shard. An owner
    must remain immutable and readable in the same partition until every
    referencing row has finished its reads.

    Returns:
        Ordinary wire columns and a dictionary of already-decoded compact
        ``PackedTensor`` media. Both follow ``meta.sample_ids`` row order. Merge
        the media dictionary after materializing the ordinary columns.

    Raises:
        ValueError: Fields are unspecified, or sparse wire data or geometry is
            invalid.
        KeyError: A requested field is missing from one of its selected rows.
    """
    if select_fields is None:
        raise ValueError("fetch_columns requires explicit select_fields")
    tags = meta.tags or []
    compact = any(MEDIA_OWNER_TAG in tag for tag in tags)
    all_rows = tuple(range(len(meta.sample_ids)))
    mask_rows = None
    if MEDIA_TOKEN_VALIDITY_MASK_FIELD in select_fields and any(
        MEDIA_TOKEN_VALIDITY_PRESENT_TAG in tag for tag in tags
    ):
        if len(tags) != len(all_rows) or any(
            type(tag.get(MEDIA_TOKEN_VALIDITY_PRESENT_TAG)) is not bool for tag in tags
        ):
            raise ValueError("media-token validity presence must describe every row")
        mask_rows = tuple(
            i for i, tag in enumerate(tags) if tag[MEDIA_TOKEN_VALIDITY_PRESENT_TAG]
        )
    authenticated_masks: dict[int, torch.Tensor] = {}
    groups: dict[tuple[tuple[int, ...], tuple[str, ...], bool], list[str]] = {}
    for key in select_fields:
        indices, sources = all_rows, tuple(meta.sample_ids)
        packed = key in PACKED_MULTIMODAL_FIELDS and meta.tags is not None
        if key == MEDIA_TOKEN_VALIDITY_MASK_FIELD and mask_rows is not None:
            indices = mask_rows
            sources = tuple(meta.sample_ids[i] for i in indices)
        if packed:
            indices = tuple(
                i
                for i, tag in enumerate(tags)
                if tag.get(row_shapes_key(key), {}).get("shapes")
            )
            sources = tuple(
                tags[i].get(MEDIA_OWNER_TAG, meta.sample_ids[i]) for i in indices
            )
        if indices:
            groups.setdefault((indices, sources, compact and packed), []).append(key)

    result = TensorDict({}, batch_size=[len(all_rows)])
    media: dict[str, PackedTensor] = {}
    for (indices, sources, decode), fields in groups.items():
        own = [meta.sample_ids[i] for i in indices]
        ids = list(dict.fromkeys(sources)) if decode or sources != tuple(own) else own
        fetched = dp_client.get_samples(
            sample_ids=ids, partition_id=meta.partition_id, select_fields=fields
        )
        if decode:
            owners = dict(zip(sources, indices))
            decoded: dict[str, Any] = dict(fetched.items())
            reassemble_packed_multimodal(decoded, [tags[owners[s]] for s in ids])
            positions = {owner: i for i, owner in enumerate(ids)}
            rows = [len(ids)] * len(all_rows)
            for row, source in zip(indices, sources, strict=True):
                rows[row] = positions[source]
            for key, packed_value in decoded.items():
                packed_value.enable_deduplication()  # Preserve IDs through concat.
                if len(indices) < len(all_rows):
                    packed_value = PackedTensor.concat(
                        [packed_value, PackedTensor.empty_rows_like(packed_value, 1)]
                    )
                media[key] = packed_value.slice(rows)
            continue
        for key in fields:
            value = fetched[key]
            if key == MEDIA_TOKEN_VALIDITY_MASK_FIELD and mask_rows != all_rows and mask_rows is not None:
                if not isinstance(value, torch.Tensor) or value.dtype != torch.bool:
                    raise ValueError("authenticated media-token validity masks must be bool tensors")
                authenticated_masks.update(zip(indices, value.unbind(), strict=True))
                continue
            if ids != list(meta.sample_ids):
                if not isinstance(value, torch.Tensor) or (
                    not value.is_nested and value.ndim != 2
                ):
                    raise ValueError(
                        f"Sparse media field {key!r} must have flattened 1D row payloads"
                    )
                fetched_rows = list(value.unbind())
                if len(fetched_rows) != len(ids):
                    raise ValueError(
                        f"Sparse media field {key!r} returned {len(fetched_rows)} rows; "
                        f"expected {len(ids)}"
                    )
                if any(row.ndim != 1 for row in fetched_rows):
                    raise ValueError(
                        f"Sparse media field {key!r} must have flattened 1D row payloads"
                    )
                # Both dense equal-sized rows and jagged rows preserve the
                # same boundaries. Geometry validation still runs downstream.
                parts = dict(zip(ids, fetched_rows, strict=True))
                rows = [parts[ids[0]].new_empty(0) for _ in all_rows]
                for i, source in zip(indices, sources, strict=True):
                    rows[i] = parts[source]
                value = torch.nested.as_nested_tensor(rows, layout=torch.jagged)
            result[key] = value
    if mask_rows and mask_rows != all_rows:
        # Reconstruct geometry for both ordinary and compact/shared-owner media.
        # No payload or stored metadata is written by this read-side view.
        legacy_media: dict[str, Any] = dict(result.items())
        legacy_media.update(media)
        reassemble_packed_multimodal(legacy_media, meta.tags)
        if not any(name in legacy_media for name in ("pixel_values", "imgs_sizes")) and any(
            index not in authenticated_masks
            and any(row_shapes_key(name) in tags[index] for name in ("pixel_values", "imgs_sizes"))
            for index in all_rows
        ):
            raise ValueError("mixed media-mask schemas require fetching legacy image geometry")
        counts = image_counts_by_row(legacy_media, len(all_rows))
        lengths = meta.sequence_lengths
        if counts is None or lengths is None or len(lengths) != len(all_rows):
            raise ValueError("mixed media-mask schemas require readable per-row image geometry and lengths")
        template = next(iter(authenticated_masks.values()))
        rows = []
        for index, length in enumerate(lengths):
            if type(length) is not int or length < 0:
                raise ValueError("media-token validity row lengths must be nonnegative ints")
            if index in authenticated_masks:
                row = authenticated_masks[index]
                if row.ndim != 1 or row.numel() != length:
                    raise ValueError("authenticated media-token validity mask must match its row length")
            else:
                # Exactly the legacy image-anchor predicate: media-bearing rows
                # allow their placeholder tokens; empty rows allow none. Bits at
                # other token IDs are irrelevant, for every model placeholder ID.
                row = torch.full((length,), counts[index] > 0, dtype=torch.bool, device=template.device)
            rows.append(row)
        result[MEDIA_TOKEN_VALIDITY_MASK_FIELD] = torch.nested.as_nested_tensor(
            rows, layout=torch.jagged
        )
    return result, media


def read_columns(
    dp_client: DataPlaneClient,
    meta: KVBatchMeta,
    select_fields: Sequence[str],
    *,
    layout: Layout = "padded",
    pad_value_dict: dict[str, Any] | None = None,
) -> BatchedDataDict[Any]:
    """``fetch_columns → materialize``, with fetches grouped by row set.

    Pads to ``meta.extra_info[GLOBAL_FORWARD_PAD_SEQLEN]`` (minted on
    the driver by ``TQPolicy._stamp_pad_seqlen`` and inherited by every
    per-rank shard via :func:`shard_meta_for_dp`) — so driver-fetched
    and worker-returned columns land at one identical seq dim.

    Args:
        dp_client: Data-plane client used for the underlying fetch.
        meta: ``KVBatchMeta`` describing the keys to fetch.
        select_fields: Fields to fetch.
        layout: Materialization layout (``"padded"`` or ``"jagged"``).
        pad_value_dict: Per-field pad value for jagged tensors (e.g.
            ``input_ids → pad_token_id``); defaults to 0.

    Returns:
        ``BatchedDataDict`` with the requested fields, materialized.

    Raises:
        ValueError: Sparse media wire data or metadata is invalid.
        KeyError: A requested field is missing from one of its selected rows.
    """
    td, shared_media = fetch_columns(dp_client, meta, select_fields)
    pad_to_seqlen = int((meta.extra_info or {}).get(GLOBAL_FORWARD_PAD_SEQLEN, 0))
    data = materialize(
        td,
        layout=layout,
        pad_value_dict=pad_value_dict,
        pad_to_seqlen=pad_to_seqlen,
        tags=meta.tags,
    )
    data.update(shared_media)
    attach_message_log_view(data)
    return data


def write_columns(
    dp_client: DataPlaneClient,
    meta: KVBatchMeta,
    fields: "dict[str, torch.Tensor | np.ndarray]",
) -> None:
    """``put_samples(meta.sample_ids, fields=...)``.

    Per-token tensor fields are converted to jagged via
    :func:`pack_jagged_fields` so they land in TQ with the same row
    lengths as the initial put. ``np.ndarray(dtype=object)`` leaves
    pass through as-is.

    Args:
        dp_client: Data-plane client used for the underlying put.
        meta: ``KVBatchMeta`` describing the keys being written.
        fields: Map of field name to tensor or object array.
    """
    if not fields:
        return

    seq_lens = meta.sequence_lengths
    lengths = torch.tensor(seq_lens, dtype=torch.long) if seq_lens is not None else None
    td = pack_jagged_fields(
        fields,
        lengths=lengths,
        token_aligned_fields=TOKEN_ALIGNED_FIELDS,
    )
    dp_client.put_samples(
        sample_ids=meta.sample_ids,
        partition_id=meta.partition_id,
        fields=td,
    )


def kv_first_write(
    final_batch_cpu: BatchedDataDict[Any],
    *,
    sample_ids: Sequence[str],
    dp_client: DataPlaneClient,
    partition_id: str,
    extra_info: dict[str, Any] | None = None,
    task_name: str = "train",
    pad_to_multiple: int = 1,
    tags: list[dict[str, Any]] | None = None,
) -> KVBatchMeta:
    """Single flat ``put_samples`` of every tensor field in ``final_batch_cpu``.

    The rollout actor's first put of a partition. Caller mints
    ``sample_ids`` (verl-style) — the helper is rollout-shape-agnostic.

    Args:
        final_batch_cpu: Rollout output already on CPU. Must contain
            ``"sample_mask"`` (used as batch-size oracle: ``shape[0] == N``)
            and ``"input_lengths"`` (per-row valid lengths for the jagged
            pack). Tensor fields are packed jagged via
            :func:`pack_jagged_fields`; ``np.ndarray(dtype=object)``
            leaves pass through.
        sample_ids: Pre-minted per-sample ids, one per row of
            ``final_batch_cpu``.
        dp_client: Data-plane client used for the put.
        partition_id: TQ partition to write into.
        extra_info: Optional extra fields to attach to the returned meta.
        task_name: Consumer task tag stamped on the returned meta.
        pad_to_multiple: Seq-dim alignment recorded in ``extra_info`` so
            readers pad to a multiple compatible with downstream backends
            (mcore SP, PyTorch CP).
        tags: Optional per-sample primitive metadata (one dict per row).
            Stored on the TQ controller alongside the samples; travels
            with ``KVBatchMeta`` through ``subset`` / ``concat`` / ``slice``
            so consumers can filter on it without fetching tensor data.

    Returns:
        ``KVBatchMeta`` covering the written samples.
    """
    n = int(final_batch_cpu["sample_mask"].shape[0])
    if n == 0 or len(sample_ids) != n:
        raise ValueError(
            f"kv_first_write: sample_ids ({len(sample_ids)}) must match batch size ({n})"
        )
    if tags is not None and len(tags) != n:
        raise ValueError(
            f"kv_first_write: tags ({len(tags)}) must match batch size ({n})"
        )
    lengths = final_batch_cpu["input_lengths"]
    # Binary wire dispatch: only ``torch.Tensor`` (including
    # ``torch.nested``) and ``np.ndarray[object]`` cross the codec.
    # Raise loudly on anything else instead of silently dropping —
    # that's the class of silent-drop bug that let PackedTensor
    # pixel_values disappear from the TQ pipe pre-Option B.
    fields: dict[str, torch.Tensor | np.ndarray] = {}
    for k, v in final_batch_cpu.items():
        if isinstance(v, torch.Tensor) or (
            isinstance(v, np.ndarray) and v.dtype == object
        ):
            fields[k] = v
        else:
            raise TypeError(
                f"Field {k!r}: unexpected wire type {type(v).__name__}. "
                "Only torch.Tensor (incl. torch.nested) and "
                "np.ndarray[object] cross the wire boundary. Convert "
                "domain-layer wrappers (e.g. PackedTensor via "
                "torch.nested.as_nested_tensor) in the rollout actor "
                "before calling kv_first_write."
            )
    td = pack_jagged_fields(
        fields,
        lengths=lengths,
        token_aligned_fields=TOKEN_ALIGNED_FIELDS,
    )
    dp_client.put_samples(
        sample_ids=list(sample_ids),
        partition_id=partition_id,
        fields=td,
        tags=tags,
    )

    extras = dict(extra_info or {})
    if pad_to_multiple > 1:
        extras["pad_to_multiple"] = int(pad_to_multiple)
    return KVBatchMeta(
        partition_id=partition_id,
        task_name=task_name,
        sample_ids=list(sample_ids),
        fields=list(td.keys()),
        sequence_lengths=[int(s) for s in lengths.tolist()],
        extra_info=extras,
        tags=[dict(t) for t in tags] if tags is not None else None,
    )
