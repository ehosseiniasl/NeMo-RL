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

"""Moving whole micro-batches between MIMO LLM replicas."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nemo_rl.data.energon.mimo_image_split import (
    FAILED_IMAGE_DOCUMENTS_KEY,
    SLOWEST_ENCODER_RANK_COST_KEY,
    assign_microbatches_to_replicas,
)
from nemo_rl.data.energon.mimo_microbatch_balance import (
    balance_lookahead_block,
    balance_microbatches_across_replicas,
    plan_lookahead_block,
)
from nemo_rl.data.multimodal_utils import IMAGE_TOKEN_PLACEMENT_KEY, PackedTensor
from nemo_rl.distributed.batched_data_dict import BatchedDataDict

PAD = 0
ENCODER_RANKS = 2
# Per LLM replica, the cost of each micro-batch. In the first set, micro-batch 0
# of replica 0 swaps with micro-batch 2 of replica 1. The second set only orders
# the micro-batches of each replica. In the third set, replica 0 gets
# micro-batches 1 and 0 of replica 1, in that order.
COSTS = (
    [[9, 5, 8, 6], [3, 5, 2, 4]],
    [[5, 6, 5, 5], [5, 5, 6, 5]],
    [[7, 28, 10, 21], [29, 29, 0, 27]],
)


def _batch(replica: int, encoder_rank: int) -> BatchedDataDict:
    """The micro-batches of one encoder rank, one row each.

    The text depends on the micro-batch, the pixels on the micro-batch and the
    encoder rank. The replicas pad to different widths, micro-batch 1 has no
    pixels, and encoder rank (1, 1) has no pixel field at all.
    """
    lengths = [3 + slot + replica for slot in range(4)]
    input_ids = torch.full((4, 6 + replica), PAD)
    for slot, length in enumerate(lengths):
        input_ids[slot, :length] = torch.arange(length) + 100 * replica + 10 * slot + 1
    batch = BatchedDataDict(
        {
            "input_ids": input_ids,
            "input_lengths": torch.tensor(lengths),
            "token_mask": (input_ids != PAD).float(),
            "sample_mask": torch.ones(4),
            "cu_seqlens": PackedTensor(
                [torch.tensor([0, n], dtype=torch.int32) for n in lengths], 0
            ),
            "source_ids": [[f"replica{replica}-slot{slot}"] for slot in range(4)],
            IMAGE_TOKEN_PLACEMENT_KEY: PackedTensor(
                [torch.tensor([[0, slot + 1]]) for slot in range(4)], 0
            ),
        }
    )
    if (replica, encoder_rank) != (1, 1):
        generator = torch.Generator().manual_seed(10 * replica + encoder_rank)
        batch["pixel_values"] = PackedTensor(
            [
                None
                if slot == 1
                else torch.randn((1, 2 + slot, 12), generator=generator).bfloat16()
                for slot in range(4)
            ],
            0,
            preprocess_mode="patchify",
            preprocess_kwargs={"patch_dim": 2},
        )
    return batch


def _with_reports(
    batch: BatchedDataDict, costs: list[int], failed_documents: list[list[int]]
) -> BatchedDataDict:
    """Add the keys that the own-image decode gives and the balance pops."""
    batch[SLOWEST_ENCODER_RANK_COST_KEY] = torch.tensor(costs)
    batch[FAILED_IMAGE_DOCUMENTS_KEY] = failed_documents
    return batch


def _assert_same(got: BatchedDataDict, want: BatchedDataDict) -> None:
    assert got.keys() == want.keys()
    for key, value in want.items():
        if isinstance(value, PackedTensor):
            assert len(got[key]) == len(value), key
            for row in range(len(value)):
                pairs = zip(
                    got[key].slice([row]).tensors,
                    value.slice([row]).tensors,
                    strict=True,
                )
                for have, expected in pairs:
                    assert (have is None) == (expected is None), (key, row)
                    if expected is not None:
                        assert have.dtype == expected.dtype, (key, row)
                        assert torch.equal(have, expected), (key, row)
        elif torch.is_tensor(value):
            assert got[key].dtype == value.dtype and torch.equal(got[key], value), key
        else:
            assert got[key] == value, key


def _expected(
    replica: int, encoder_rank: int, costs: list[list[int]]
) -> BatchedDataDict:
    """The assigned micro-batches, as their source encoder ranks hold them."""
    rows_in_train_order = [
        _batch(source, encoder_rank).select_indices([slot])
        for source, slot in assign_microbatches_to_replicas(costs)[replica]
    ]
    return BatchedDataDict.from_batches(
        rows_in_train_order,
        pad_value_dict={"input_ids": PAD},
        allow_missing_packed_tensors=True,
    )


def _balance_and_compare_on_rank(rank: int, world_size: int) -> None:
    """2 LLM replicas. On NCCL, a gloo group moves the control data."""
    num_encoder_ranks = world_size // 2
    replica, encoder_rank = divmod(rank, num_encoder_ranks)
    data_group = dist.group.WORLD
    control_group = (
        dist.new_group(backend="gloo") if dist.get_backend() == "nccl" else data_group
    )
    for costs in COSTS:
        balanced = balance_microbatches_across_replicas(
            _with_reports(_batch(replica, encoder_rank), costs[replica], [[]] * 4),
            control_group=control_group,
            data_group=data_group,
            num_encoder_ranks=num_encoder_ranks,
            pad_token_id=PAD,
        )
        _assert_same(balanced, _expected(replica, encoder_rank, costs))


def _run_on_gloo(
    rank: int,
    world_size: int,
    init_file: str,
    queue,
    check_on_rank: Callable[[int, int], None],
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size
    )
    try:
        check_on_rank(rank, world_size)
        queue.put((rank, "ok"))
    except Exception as error:  # pragma: no cover - reported to the parent
        queue.put((rank, f"{type(error).__name__}: {error}"))
    finally:
        dist.destroy_process_group()


def _assert_ok_on_gloo(
    tmp_path: Path, world_size: int, check_on_rank: Callable[[int, int], None]
) -> None:
    """Run ``check_on_rank`` on each rank of a gloo world; every rank must pass."""
    context = mp.get_context("spawn")
    queue = context.Queue()
    processes = [
        context.Process(
            target=_run_on_gloo,
            args=(rank, world_size, str(tmp_path / "init"), queue, check_on_rank),
        )
        for rank in range(world_size)
    ]
    for process in processes:
        process.start()
    try:
        results = dict(queue.get(timeout=120) for _ in processes)
    finally:
        for process in processes:
            process.join(timeout=30)
            if process.is_alive():
                process.terminate()
    assert results == dict.fromkeys(range(world_size), "ok")


def test_moved_microbatches_are_the_source_ranks_rows(tmp_path: Path) -> None:
    """Encoder rank (i, k) gets replica j's micro-batches from encoder rank (j, k).

    2 LLM replicas x 2 encoder ranks, over gloo.
    """
    _assert_ok_on_gloo(tmp_path, 2 * ENCODER_RANKS, _balance_and_compare_on_rank)


def test_microbatches_move_over_nccl(distributed_test_runner) -> None:
    """2 LLM replicas x 1 encoder rank: the bytes go GPU to GPU over NCCL."""
    distributed_test_runner(_balance_and_compare_on_rank, world_size=2)


def test_one_replica_only_orders_its_microbatches() -> None:
    # No process group exists: every encoder rank reports what this rank reports.
    group = SimpleNamespace(size=lambda: ENCODER_RANKS, rank=lambda: 1)
    batch = _batch(0, 1)
    with patch.object(
        dist,
        "all_gather_object",
        side_effect=lambda reports, report, group: reports.__setitem__(
            slice(None), [report] * len(reports)
        ),
    ):
        balanced = balance_microbatches_across_replicas(
            _with_reports(_batch(0, 1), [1, 4, 2, 3], [[]] * 4),
            control_group=group,
            data_group=group,
            num_encoder_ranks=ENCODER_RANKS,
            pad_token_id=PAD,
        )
    _assert_same(balanced, batch.select_indices([2, 1, 3, 0]))


def _mask_failed_document_on_rank(rank: int, world_size: int) -> None:
    # 2 LLM replicas x 2 encoder ranks. Micro-batch 0 holds documents [0, 4) and
    # [4, 8), micro-batch 1 one document [0, 8). In replica 0, only encoder rank
    # 1 owns the failed image of document 1 of micro-batch 0, only encoder rank 0
    # the one of micro-batch 1. Micro-batch 0 of replica 0 moves to replica 1.
    costs = [[6, 4], [1, 1]]
    assert assign_microbatches_to_replicas(costs) == [
        [(0, 1), (1, 0)],
        [(0, 0), (1, 1)],
    ]
    replica, encoder_rank = divmod(rank, 2)
    batch = BatchedDataDict(
        {
            "token_mask": torch.ones(2, 8),
            "sample_mask": torch.ones(2),
            "cu_seqlens_padded": PackedTensor(
                [torch.tensor([0, 4, 8]), torch.tensor([0, 8])], 0
            ),
        }
    )
    failed_documents = (
        [[], []] if replica == 1 else [[1], []] if encoder_rank == 1 else [[], [0]]
    )
    balanced = balance_microbatches_across_replicas(
        _with_reports(batch, costs[replica], failed_documents),
        control_group=dist.group.WORLD,
        data_group=dist.group.WORLD,
        num_encoder_ranks=2,
        pad_token_id=PAD,
    )
    if replica == 0:
        assert balanced["token_mask"].tolist() == [[0] * 8, [1] * 8]
        assert balanced["sample_mask"].tolist() == [0, 1]
    else:
        assert balanced["token_mask"].tolist() == [[1] * 4 + [0] * 4, [1] * 8]
        assert balanced["sample_mask"].tolist() == [1, 1]


def test_the_training_replica_masks_a_failed_document(tmp_path: Path) -> None:
    _assert_ok_on_gloo(tmp_path, 2 * ENCODER_RANKS, _mask_failed_document_on_rank)


def _fail_load_on_rank_0(rank: int, world_size: int) -> None:
    load_error = ValueError("unreadable shard") if rank == 0 else None
    batch = None if rank == 0 else _with_reports(_batch(0, 1), [1] * 4, [[]] * 4)
    with pytest.raises(
        ValueError if rank == 0 else RuntimeError,
        match="unreadable shard" if rank == 0 else r"Encoder ranks \[0\] failed",
    ):
        balance_microbatches_across_replicas(
            batch,
            control_group=dist.group.WORLD,
            data_group=dist.group.WORLD,
            num_encoder_ranks=1,
            pad_token_id=PAD,
            load_error=load_error,
        )


def test_a_failed_load_stops_every_encoder_rank(tmp_path: Path) -> None:
    _assert_ok_on_gloo(tmp_path, 2, _fail_load_on_rank_0)


def test_lookahead_plan_trains_the_long_microbatches_of_all_replicas_together() -> None:
    # 2 updates x 2 replicas x 2 micro-batches: replica 0 loaded 0-3, replica 1
    # loaded 4-7. 1 and 6 are long; the lowest encoder cost ends each lane.
    llm_costs, encoder_costs = (
        [10, 300, 20, 30, 15, 25, 280, 5],
        [3, 9, 4, 1, 2, 8, 7, 0],
    )
    plan = plan_lookahead_block(
        llm_costs, encoder_costs, [0] * 4 + [1] * 4, 2, 2, encoder_tokens=6
    )
    assert plan == [[[6, 3], [1, 4]], [[2, 0], [5, 7]]]
    # Train order: by encoder cost up, the lowest last.
    assert plan_lookahead_block(
        [1] * 4, [3, 1, 4, 2], [0] * 4, 1, 1, encoder_tokens=6
    ) == [[[3, 0, 2, 1]]]


# Per update, each replica's micro-batches as (source replica, row of the block).
BLOCK_PLAN = [
    [[(0, 5), (1, 0), (0, 0), (0, 2)], [(1, 6), (1, 1), (0, 1), (1, 3)]],
    [[(0, 4), (1, 2), (0, 3), (1, 7)], [(0, 6), (0, 7), (1, 4), (1, 5)]],
]


def _move_block_and_compare_on_rank(rank: int, world_size: int) -> None:
    """2 LLM replicas load 2 updates of 4 micro-batches; BLOCK_PLAN moves them.

    Only the last encoder rank of replica 1 sees the failed document of its row 0,
    which trains on replica 0: both its encoder ranks mask it.
    """
    num_encoder_ranks = world_size // 2
    replica, encoder_rank = divmod(rank, num_encoder_ranks)

    def loaded(source: int, update: int) -> BatchedDataDict:
        batch = _batch(source + 2 * update, encoder_rank)
        batch["cu_seqlens_padded"] = batch["cu_seqlens"]
        return batch

    failed = [[[]] * 4] * 2
    if (replica, encoder_rank) == (1, num_encoder_ranks - 1):
        failed[0] = [[0]] + [[]] * 3
    plan = [[[8 * r + row for r, row in lane] for lane in u] for u in BLOCK_PLAN]
    with patch(
        "nemo_rl.data.energon.mimo_microbatch_balance.plan_lookahead_block",
        return_value=plan,
    ):
        updates = balance_lookahead_block(
            [_with_reports(loaded(replica, u), [1] * 4, failed[u]) for u in (0, 1)],
            group=dist.group.WORLD,
            num_encoder_ranks=num_encoder_ranks,
            pad_token_id=PAD,
            attention_tokens=174_000,
            encoder_tokens=6,
        )
    for update, lanes in enumerate(BLOCK_PLAN):
        expected = BatchedDataDict.from_batches(
            [
                loaded(r, row // 4).select_indices([row % 4])
                for r, row in lanes[replica]
            ],
            pad_value_dict={"input_ids": PAD},
            allow_missing_packed_tensors=True,
        )
        # As wide as the update's longest micro-batch, not as its loaded batches.
        width = int(expected["input_lengths"].max())
        for key in ("input_ids", "token_mask"):
            expected[key] = expected[key][:, :width]
        if (update, replica) == (0, 0):
            expected["token_mask"][1] = expected["sample_mask"][1] = 0
        _assert_same(updates[update](), expected)


def test_a_lookahead_block_moves_microbatches_across_replicas_and_updates(
    tmp_path: Path,
) -> None:
    _assert_ok_on_gloo(tmp_path, 2 * ENCODER_RANKS, _move_block_and_compare_on_rank)


def test_a_lookahead_rank_that_fails_after_it_starts_its_report_gathers_none() -> None:
    reports = []
    with (
        patch.object(
            dist,
            "all_gather_object",
            side_effect=lambda gathered, report, group: reports.append(report),
        ),
        patch(
            "nemo_rl.data.energon.mimo_microbatch_balance._to_bytes",
            side_effect=ValueError("bad row"),
        ),
        pytest.raises(ValueError, match="bad row"),
    ):
        balance_lookahead_block(
            [_with_reports(_batch(0, 0), [1] * 4, [[]] * 4)],
            group=SimpleNamespace(size=lambda: 1),
            num_encoder_ranks=1,
            pad_token_id=PAD,
            attention_tokens=174_000,
            encoder_tokens=6,
        )
    assert reports == [None]
