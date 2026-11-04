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

from __future__ import annotations

import time
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, call

import pytest
import ray

from nemo_rl.data_plane import KVBatchMeta
from nemo_rl.data_plane.schema import (
    GLOBAL_FORWARD_PAD_SEQLEN,
    MICRO_BATCH_INDICES,
    MICRO_BATCH_LENGTHS,
)
from nemo_rl.data_plane.worker_mixin import OrderedTrainStepMixin, TQWorkerMixin
from nemo_rl.distributed.named_sharding import GTP_WEIGHT_REMAT_AXIS
from nemo_rl.models.megatron.mimo import MIMOSFTConfig
from nemo_rl.models.policy.tq_policy import TQPolicy


def _meta(rank: int, fields: list[str]) -> KVBatchMeta:
    return KVBatchMeta(
        partition_id="train",
        task_name="loader",
        sample_ids=[f"rank-{rank}-sample-0", f"rank-{rank}-sample-1"],
        fields=fields,
        sequence_lengths=[8 + rank, 16 + 8 * rank],
        extra_info={"logical_dp_rank": rank},
    )


def _policy() -> tuple[TQPolicy, MagicMock]:
    policy = object.__new__(TQPolicy)
    policy.cfg = {"train_global_batch_size": 4, "train_micro_batch_size": 1}
    policy.mimo_config = None
    policy._router_replay_enabled = False
    policy._opd_full_field = None  # opd_full off, as __init__ leaves it
    policy.flops_tracker = None
    policy.sharding_annotations = MagicMock()
    policy.sharding_annotations.names = [
        "pipeline_parallel",
        "data_parallel",
        "context_parallel",
        "tensor_parallel",
    ]
    policy.sharding_annotations.get_axis_size.return_value = 2
    worker_group = MagicMock()
    worker_group.cluster.world_size.return_value = 8
    policy.worker_group = worker_group
    return policy, worker_group


def test_submit_train_step_routes_mimo_roles_and_empty_helpers() -> None:
    policy, worker_group = _policy()
    policy.mimo_config = MIMOSFTConfig(parallelism={})
    metas = [_meta(0, ["input_ids", "pixel_values"]), _meta(0, ["input_ids"])]
    stamped = policy._stamp_placed_pad_seqlen(metas)
    loss_fn = object()

    refs = policy.submit_train_step(
        loss_fn, metas, delivery_ranks=[(0,), (4, 5, 6, 7)], step=2, previous_step=1
    )

    assert refs is worker_group.run_all_workers_multiple_data.return_value
    dispatch = worker_group.run_all_workers_multiple_data.call_args
    encoder, language = [replace(meta, task_name="train") for meta in stamped]
    assert dispatch.args[0] == "run_train_step_presharded"
    assert dispatch.kwargs["meta"] == [encoder, None, None, None, *[language] * 4]
    assert dispatch.kwargs["common_kwargs"] == {
        "loss_fn": loss_fn,
        "num_microbatches": len(metas[0].sample_ids),
        "sequence_length": stamped[0].extra_info[GLOBAL_FORWARD_PAD_SEQLEN],
        "step": 2,
        "previous_step": 1,
    }


def _submit(policy: TQPolicy, metas: list[KVBatchMeta]) -> list[KVBatchMeta]:
    """Submit one placed step over 8 workers and return each worker's meta."""
    lane_width = 8 // len(metas)
    policy.submit_train_step(
        object(),
        metas,
        delivery_ranks=[
            tuple(range(lane * lane_width, (lane + 1) * lane_width))
            for lane in range(len(metas))
        ],
        step=1,
    )
    return policy.worker_group.run_all_workers_multiple_data.call_args.kwargs["meta"]


def test_submit_train_step_keeps_fields_and_replica_delivery() -> None:
    policy, worker_group = _policy()
    dp_metas = [
        _meta(0, ["input_ids", "pixel_values"]),
        _meta(1, ["input_ids", "image_grid_thw"]),
    ]

    dispatched = _submit(policy, dp_metas)

    # Every TP/CP/PP replica of a lane gets that lane's meta.
    assert [meta.fields for meta in dispatched] == [
        ["input_ids", "pixel_values"]
    ] * 4 + [["input_ids", "image_grid_thw"]] * 4
    assert {meta.task_name for meta in dispatched} == {"train"}
    assert {meta.extra_info[GLOBAL_FORWARD_PAD_SEQLEN] for meta in dispatched} == {24}
    dispatch = worker_group.run_all_workers_multiple_data.call_args
    assert dispatch.args[0] == "run_train_step_presharded"
    assert set(dispatch.kwargs["common_kwargs"]) == {"loss_fn", "step", "previous_step"}


def test_submit_train_step_counts_only_this_steps_flops() -> None:
    policy, _ = _policy()
    policy.flops_tracker = MagicMock()

    _submit(policy, [_meta(0, ["input_ids"]), _meta(1, ["input_ids"])])

    # begin_train_step no longer runs on the driver, so submit owns the reset.
    assert policy.flops_tracker.mock_calls == [
        call.reset(),
        call.track_batch([8, 16]),
        call.track_batch([9, 24]),
    ]


def test_submit_train_step_requires_one_batch_per_logical_rank() -> None:
    policy, worker_group = _policy()

    with pytest.raises(ValueError, match="one batch per logical data rank"):
        _submit(policy, [_meta(0, ["input_ids"])])

    worker_group.run_all_workers_multiple_data.assert_not_called()


def test_submit_train_step_counts_dp_and_gtp_lanes() -> None:
    policy, _ = _policy()
    policy.sharding_annotations.names.insert(2, GTP_WEIGHT_REMAT_AXIS)
    policy.sharding_annotations.get_axis_size.side_effect = {
        "data_parallel": 2,
        GTP_WEIGHT_REMAT_AXIS: 2,
    }.__getitem__
    dp_metas = [_meta(rank, ["input_ids"]) for rank in range(4)]

    dispatched = _submit(policy, dp_metas)

    lanes = [meta.extra_info["logical_dp_rank"] for meta in dispatched]
    assert lanes == [0, 0, 1, 1, 2, 2, 3, 3]


def test_submit_train_step_rejects_dynamic_batching() -> None:
    policy, worker_group = _policy()
    policy.use_dynamic_batches = True
    policy.dynamic_batching_args = {}
    policy.cfg["dynamic_batching"] = {"train_mb_tokens": 4096}

    with pytest.raises(ValueError, match="dynamic batching"):
        _submit(policy, [_meta(0, ["input_ids"]), _meta(1, ["input_ids"])])

    worker_group.run_all_workers_multiple_data.assert_not_called()


def test_submit_train_step_requires_producer_packing_shapes() -> None:
    policy, worker_group = _policy()
    policy.use_sequence_packing = True
    policy.sequence_packing_args = {"algorithm": "modified_first_fit_decreasing"}
    policy.cfg["sequence_packing"] = {"train_mb_tokens": 4096}

    with pytest.raises(ValueError, match="producer microbatch shapes"):
        _submit(policy, [_meta(0, ["input_ids"]), _meta(1, ["input_ids"])])

    worker_group.run_all_workers_multiple_data.assert_not_called()


def test_submit_train_step_accepts_producer_packing_shapes() -> None:
    policy, _ = _policy()
    policy.use_sequence_packing = True
    policy.sequence_packing_args = {"algorithm": "modified_first_fit_decreasing"}
    policy.cfg["sequence_packing"] = {"train_mb_tokens": 4096}
    dp_metas = [_meta(0, ["input_ids"]), _meta(1, ["input_ids"])]
    for meta in dp_metas:
        meta.extra_info[MICRO_BATCH_INDICES] = [[[0, 1], [1, 2]]]
        meta.extra_info[MICRO_BATCH_LENGTHS] = [[8, 16]]

    dispatched = _submit(policy, dp_metas)

    for meta in dispatched:
        assert meta.extra_info[MICRO_BATCH_INDICES] == [[[0, 1], [1, 2]]]
        assert meta.extra_info[MICRO_BATCH_LENGTHS] == [[8, 16]]
        assert meta.extra_info[GLOBAL_FORWARD_PAD_SEQLEN] == 24


def test_train_microbatches_gtp_rejects_dp_only_dispatch() -> None:
    policy, worker_group = _policy()
    policy.sharding_annotations.names.insert(2, GTP_WEIGHT_REMAT_AXIS)
    with pytest.raises(ValueError, match="producer-placed metadata"):
        policy._dispatch_train_microbatches([_meta(0, ["input_ids"])], timer=None)
    worker_group.run_all_workers_sharded_data.assert_not_called()


@ray.remote(num_cpus=0)
class _StepWorker(OrderedTrainStepMixin, TQWorkerMixin):
    """Asyncio actor like the policy workers; records when its step phases end."""

    def __init__(self, train_seconds: float = 0.0, fail_train: bool = False) -> None:
        self._train_seconds = train_seconds
        self._fail_train = fail_train
        self._events: list[tuple[str, float]] = []

    async def events(self) -> list[tuple[str, float]]:
        return self._events

    def _fetch(self, meta: KVBatchMeta) -> dict[str, Any]:
        return {}

    def _attach_or_repack_pack_metadata(
        self, data: dict[str, Any], meta: KVBatchMeta
    ) -> dict[str, Any]:
        return data

    def _is_replica_leader(self) -> bool:
        return True

    def begin_train_step(self, loss_fn: Any, gbs: Any = None, mbs: Any = None) -> None:
        self._events.append((f"begin {loss_fn}", time.monotonic()))

    def train_microbatch(
        self, data: Any, num_microbatches: int, sequence_length: int
    ) -> None:
        time.sleep(self._train_seconds)
        if self._fail_train:
            raise RuntimeError("train failed")
        self._events.append(("train", time.monotonic()))

    def finish_train_step(self) -> dict[str, Any]:
        self._events.append(("finish", time.monotonic()))
        return {"global_loss": 1.0, "grad_norm": 0.5, "all_mb_metrics": {}}


class _ActorGroup:
    """The RayWorkerGroup fan-out TQPolicy uses, over plain actors."""

    def __init__(self, workers: list[Any]) -> None:
        self.workers = workers
        self.cluster = SimpleNamespace(world_size=lambda: len(workers))

    def run_all_workers_multiple_data(
        self,
        method_name: str,
        *,
        common_kwargs: dict[str, Any] | None = None,
        **kwargs: list[Any],
    ) -> list[ray.ObjectRef]:
        return [
            getattr(worker, method_name).remote(
                **{key: values[rank] for key, values in kwargs.items()},
                **(common_kwargs or {}),
            )
            for rank, worker in enumerate(self.workers)
        ]

    def shutdown(self, cleanup_method: str) -> bool:
        return True


def _mimo_policy(workers: list[Any]) -> TQPolicy:
    """Policy over an encoder worker (rank 0) and a language worker (rank 1)."""
    policy, _ = _policy()
    policy.mimo_config = MIMOSFTConfig(
        parallelism={
            "module_parallelisms": {
                "language": {
                    "rank_offset": 1,
                    "tensor_model_parallel_size": 1,
                    "context_parallel_size": 1,
                    "pipeline_model_parallel_size": 1,
                    "data_parallel_size": 1,
                }
            }
        },
    )
    policy.worker_group = _ActorGroup(workers)
    # Start the actors first, so that actor startup does not use up a timing margin.
    ray.get([worker.events.remote() for worker in workers])
    return policy


def _submit_mimo_step(
    policy: TQPolicy, step: int, previous_step: int | None = None
) -> list[ray.ObjectRef]:
    return policy.submit_train_step(
        step,  # the loss function: it names the step in the events
        [_meta(0, ["input_ids", "pixel_values"]), _meta(0, ["input_ids"])],
        delivery_ranks=[(0,), (1,)],
        step=step,
        previous_step=previous_step,
    )


def test_each_worker_runs_its_next_step_after_its_own_last_step() -> None:
    encoder, language = _StepWorker.remote(), _StepWorker.remote(train_seconds=1.0)
    policy = _mimo_policy([encoder, language])

    # Submitted out of order, the second step still runs after the first.
    second = _submit_mimo_step(policy, 2, previous_step=1)
    first = _submit_mimo_step(policy, 1)
    assert policy.finish_train_step(first)["loss"] == 1.0
    policy.finish_train_step(second)

    encoder_events = ray.get(encoder.events.remote())
    language_events = ray.get(language.events.remote())
    names = ["begin 1", "train", "finish", "begin 2", "train", "finish"]
    assert [name for name, _ in encoder_events] == names
    assert [name for name, _ in language_events] == names
    # The encoder ends both steps while the language worker trains the first.
    assert encoder_events[-1][1] < language_events[1][1]


def test_a_failed_step_fails_the_step_waiting_behind_it() -> None:
    encoder, language = _StepWorker.remote(), _StepWorker.remote(fail_train=True)
    policy = _mimo_policy([encoder, language])

    second = _submit_mimo_step(policy, 2, previous_step=1)
    assert ray.wait(second, timeout=1.0)[0] == []  # both wait for step 1
    first = _submit_mimo_step(policy, 1)
    with pytest.raises(RuntimeError, match="train failed"):
        policy.finish_train_step(first)
    with pytest.raises(RuntimeError, match="step 1 failed on this worker"):
        ray.get(second[1], timeout=60)

    assert [name for name, _ in ray.get(language.events.remote())] == ["begin 1"]
