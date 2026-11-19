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

import re
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, call, create_autospec, patch

import pytest

from nemo_rl.algorithms.sft_v2 import (
    SFT_V2_TEED_METRICS,
    SFTSingleControllerActor,
    SFTV2SaveState,
    _max_train_steps,
    _validate_mimo_topology_mapper,
)
from nemo_rl.data.energon.config import EnergonLoaderConfig
from nemo_rl.data.energon.sft_types import StepEnvelope
from nemo_rl.data.energon.topology import LoaderCopy
from nemo_rl.data_plane import KVBatchMeta
from nemo_rl.data_plane.interfaces import LocalDataPlaneConfig
from nemo_rl.distributed.virtual_cluster import ClusterConfig
from nemo_rl.models.policy.lm_policy import Policy
from nemo_rl.telemetry.instrumentation import TRACE_CARRIER_KWARG
from nemo_rl.utils.checkpoint import CheckpointingConfig

_ACTOR_CLS = SFTSingleControllerActor.__ray_metadata__.modified_class


def test_policy_metrics_flattens_dsa_and_microbatch_metrics() -> None:
    metrics = _ACTOR_CLS._policy_metrics(
        {
            "loss": 1.0,
            "grad_norm": 2.0,
            "all_mb_metrics": {"lr": [0.1, 0.3], "num_tokens": [3, 4]},
            "dsa_metrics": {"indexer_loss": 0.2, "indexer_raw_loss": 2.0},
        }
    )
    assert metrics == pytest.approx(
        {
            "loss": 1.0,
            "grad_norm": 2.0,
            "lr": 0.2,
            "num_tokens": 7,
            "dsa/indexer_loss": 0.2,
            "dsa/indexer_raw_loss": 2.0,
        }
    )


def _envelope(rank: int, *, source_count: int = 1) -> StepEnvelope:
    return StepEnvelope(
        meta=KVBatchMeta(
            partition_id=f"p{rank}",
            task_name="train",
            sample_ids=[f"s{rank}"],
            fields=["input_ids"],
            sequence_lengths=[8],
        ),
        logical_rank=rank,
        logical_world_size=2,
        source_ids=tuple(
            f"source-{rank}-{source_index}" for source_index in range(source_count)
        ),
        field_names=("input_ids",),
        sequence_lengths=(8,),
        load_seconds=0.1 + rank * 0.1,
        valid_tokens=4,
        load_phase_seconds={
            "iter": 0.01 + rank * 0.01,
            "prepare": 0.02,
            "post-prepare": 0.03,
            "tensordict": 0.04,
            "publish": 0.05,
        },
    )


def _controller() -> object:
    controller = object.__new__(_ACTOR_CLS)
    controller._tracer = None
    controller._trainer = MagicMock(mimo_config=None)
    controller._trainer.mimo_config = None
    controller._trainer.finish_train_step.return_value = {
        "loss": 1.0,
        "grad_norm": 0.5,
        "all_mb_metrics": {},
        "mtp_metrics": {"mtp_1_loss": 0.25},
        "step_phases": {"fetch": 0.1, "fwd_bwd": 0.2},
    }
    controller._trainer.submit_train_step.return_value = ["ref0", "ref1"]
    controller._master_config = SimpleNamespace(
        sft=SimpleNamespace(val_at_start=False, val_period=0, val_at_end=False)
    )
    controller._placement_plan = SimpleNamespace(
        logical_world_size=2,
        copies=[
            LoaderCopy(rank, 2, owner_rank=rank, delivery_ranks=(rank,))
            for rank in range(2)
        ],
    )
    controller._save_state = SFTV2SaveState(0, 0, 0, "hash")
    controller._max_steps = 1
    controller._next_step = None
    controller._load_envelopes = MagicMock(return_value=[_envelope(0), _envelope(1)])
    controller._loader_call = MagicMock(return_value=[None, None])
    controller._loss_fn = object()
    return controller


def _valid_setup_config(
    *,
    sft_overrides: dict[str, Any] | None = None,
    data_overrides: dict[str, Any] | None = None,
    policy_overrides: dict[str, dict[str, Any]] | None = None,
    metric_name: str | None = None,
) -> SimpleNamespace:
    sft = {
        "seed": 0,
        "val_period": 0,
        "val_at_start": False,
        "val_at_end": False,
        "defer_async_checkpoint_finalize": False,
        "max_num_steps": 10,
        "max_num_epochs": 1,
    }
    sft.update(sft_overrides or {})
    data = {
        "backend": "energon",
        "train": {"path": "/train", "split": "train", "virtual_epoch_length": 10},
        "validation": None,
        "max_input_seq_length": 128,
        "energon": EnergonLoaderConfig(model_family="qwen"),
    }
    data.update(data_overrides or {})
    policy = {
        "megatron_cfg": {
            "enabled": True,
            "context_parallel_size": 1,
            "tensor_model_parallel_size": 1,
            "sequence_parallel": False,
            "use_fused_linear_logprobs": True,
        },
        "sequence_packing": {"enabled": False},
        "dynamic_batching": {"enabled": False},
        "make_sequence_length_divisible_by": 1,
        "tokenizer": {},
        "train_global_batch_size": 8,
    }
    for section, values in (policy_overrides or {}).items():
        policy[section].update(values)
    # Most callers raise during validation and never read the rest. The fields below are
    # what `setup_sft_v2` needs once it gets past that, so one config serves both.
    return SimpleNamespace(
        sft=SimpleNamespace(**sft),
        data=data,
        data_plane=LocalDataPlaneConfig(),
        policy=policy,
        checkpointing=CheckpointingConfig.model_construct(metric_name=metric_name),
        cluster=SimpleNamespace(
            num_nodes=1,
            segment_size=1,
            gpus_per_node=8,
            master_port_range_low=1,
            master_port_range_high=2,
        ),
    )


def test_train_step_submits_collects_and_commits_one_update() -> None:
    controller = _controller()
    envelopes = [_envelope(0, source_count=2), _envelope(1)]
    controller._load_envelopes.return_value = envelopes

    metrics = controller._run_train_step()

    # Non-MIMO SFT collects each update before it loads the next.
    controller._trainer.submit_train_step.assert_called_once_with(
        controller._loss_fn,
        [envelope.meta for envelope in envelopes],
        delivery_ranks=[(0,), (1,)],
        step=1,
        previous_step=None,
    )
    controller._trainer.finish_train_step.assert_called_once_with(["ref0", "ref1"])
    controller._loader_call.assert_called_once_with("commit_sft_batch")
    assert controller._next_step is None
    assert controller._save_state.total_steps == 1
    assert controller._save_state.consumed_samples == 3
    assert metrics["valid_tokens"] == 8
    assert metrics["source_samples"] == 3
    assert metrics["physical_packs"] == 2
    assert {row.logger_key for row in SFT_V2_TEED_METRICS} <= set(metrics)


def test_mimo_train_step_counts_canonical_batch_once() -> None:
    controller = _controller()
    controller._trainer.mimo_config = SimpleNamespace(single_owner_loader=True)
    controller._placement_plan = SimpleNamespace(
        logical_world_size=1,
        copies=(
            LoaderCopy(
                logical_rank=0,
                logical_world_size=1,
                owner_rank=0,
                delivery_ranks=(0,),
                role="encoder",
                role_delivery_ranks={"language": (4, 5, 6, 7)},
                encoder_shard=0,
            ),
        ),
    )
    encoder = replace(
        _envelope(0, source_count=2), logical_world_size=1, mimo_role="encoder"
    )
    language_meta = replace(
        encoder.meta, partition_id="language_partition", fields=["input_ids"]
    )
    controller._load_envelopes.return_value = [
        replace(encoder, role_metas={"language": language_meta})
    ]
    metrics = controller._run_train_step()
    assert controller._save_state.consumed_samples == 2
    assert controller._save_state.total_valid_tokens == 4
    assert metrics["valid_tokens"] == 4
    assert metrics["source_samples"] == 2
    assert metrics["physical_packs"] == 1
    call = controller._trainer.submit_train_step.call_args
    encoder_meta, language_meta = call.args[1]
    assert language_meta.partition_id == "language_partition"
    assert encoder_meta.partition_id != language_meta.partition_id
    assert encoder_meta.sample_ids == language_meta.sample_ids
    assert call.kwargs["delivery_ranks"] == [(0,), (4, 5, 6, 7)]
    controller._loader_call.assert_called_once_with("commit_sft_batch")


def test_mimo_train_step_with_encoder_shards_counts_each_lane_once() -> None:
    controller = _controller()
    controller._trainer.mimo_config = SimpleNamespace(single_owner_loader=True)
    controller._placement_plan = SimpleNamespace(
        logical_world_size=1,
        copies=tuple(
            LoaderCopy(
                logical_rank=0,
                logical_world_size=1,
                owner_rank=shard,
                delivery_ranks=(shard,),
                role="encoder",
                role_delivery_ranks={"language": (4, 5, 6, 7)} if shard == 0 else {},
                encoder_shard=shard,
            )
            for shard in range(2)
        ),
    )
    encoder = replace(
        _envelope(0, source_count=2), logical_world_size=1, mimo_role="encoder"
    )
    language_meta = replace(
        encoder.meta, partition_id="language_partition", fields=["input_ids"]
    )
    shard0 = replace(encoder, role_metas={"language": language_meta})
    shard1 = replace(encoder, meta=replace(encoder.meta, partition_id="shard1"))
    controller._load_envelopes.return_value = [shard0, shard1]
    metrics = controller._run_train_step()
    assert controller._save_state.consumed_samples == 2
    assert metrics["valid_tokens"] == 4
    assert metrics["physical_packs"] == 1
    call = controller._trainer.submit_train_step.call_args
    assert [meta.partition_id for meta in call.args[1]] == [
        encoder.meta.partition_id,
        "shard1",
        "language_partition",
    ]
    assert call.kwargs["delivery_ranks"] == [(0,), (1,), (4, 5, 6, 7)]


def test_train_step_releases_the_loader_batches_on_failure() -> None:
    controller = _controller()
    controller._trainer.finish_train_step.side_effect = RuntimeError("failed")

    with pytest.raises(RuntimeError, match="failed"):
        controller._run_train_step()

    # A failed worker call fails the calls queued behind it: no policy abort.
    controller._trainer.abort_train_step.assert_not_called()
    controller._loader_call.assert_called_once_with("abort_sft_batch")
    assert controller._save_state.total_steps == 0


def test_validation_counts_source_samples_before_packing(monkeypatch: Any) -> None:
    controller = _controller()
    controller._master_config.sft = SimpleNamespace(
        val_batches=1,
        only_unmask_final=True,
        val_micro_batch_size=1,
    )
    controller._master_config.policy = {"make_sequence_length_divisible_by": 1}
    envelopes = [_envelope(0, source_count=3), _envelope(1, source_count=2)]
    controller._trainer.worker_group.run_all_workers_single_data.return_value = object()
    controller._trainer.evaluate_placed_microbatches.return_value = {
        "loss": 2.0,
        "grad_norm": 0.0,
        "all_mb_metrics": {
            "num_unmasked_tokens": [8],
            # Physical packed rows, deliberately smaller than the five sources.
            "num_valid_samples": [2],
            "answer_nll_sum": [3.0],
            "answer_exact_match_count": [1],
            "num_answer_tokens": [2],
            "num_answer_sequences": [2],
        },
    }
    monkeypatch.setattr("nemo_rl.algorithms.sft_v2.ray.get", lambda _: envelopes)

    metrics = controller._run_validation()

    assert metrics["num_valid_samples"] == 5
    assert metrics["loss"] == 2.0
    assert metrics["answer_token_ce"] == 1.5
    assert metrics["answer_exact_match_accuracy"] == 0.5


def _save_controller(
    *,
    enabled: bool = True,
    save_period: int = 10,
    metric_name: str | None = None,
    **checkpointing: Any,
) -> object:
    controller = _controller()
    controller._master_config.checkpointing = CheckpointingConfig.model_construct(
        enabled=enabled,
        save_period=save_period,
        metric_name=metric_name,
        **checkpointing,
    )
    controller._max_steps = 25
    return controller


def test_should_save_honors_save_period_ft_period_and_timeout() -> None:
    controller = _save_controller(ft_save_period=4)

    controller._save_state.total_steps = 3
    assert not controller._should_save(save_by_timeout=False)
    # A timeout save has to land between save_period boundaries, or a preempted
    # run loses everything since the last periodic save.
    assert controller._should_save(save_by_timeout=True)

    for step in (4, 10, 25):  # ft_save_period, save_period, final step
        controller._save_state.total_steps = step
        assert controller._should_save(save_by_timeout=False)


def test_should_save_is_disabled_by_the_checkpointing_flag() -> None:
    controller = _save_controller(enabled=False)
    controller._save_state.total_steps = 10

    assert not controller._should_save(save_by_timeout=True)


def test_run_stops_after_a_timeout_checkpoint() -> None:
    controller = _save_controller()
    controller._max_steps = 5
    controller._logger = MagicMock()
    controller._checkpointer = MagicMock()
    controller._close_loaders = MagicMock()
    controller._save_checkpoint = MagicMock()
    controller._timeout = MagicMock()
    controller._timeout.check_save.side_effect = [False, True]

    def advance() -> dict[str, Any]:
        controller._save_state.total_steps += 1
        return {}

    controller._run_train_step = MagicMock(side_effect=advance)
    with patch("nemo_rl.algorithms.sft_v2.shutdown_telemetry") as shutdown:
        controller.run()

    # check_save latches after firing once, so the loop must exit instead of
    # training unsaved until the walltime kill.
    assert controller._run_train_step.call_count == 2
    controller._save_checkpoint.assert_called_once_with({})
    shutdown.assert_called_once_with()


def _mimo_run_controller(*, max_steps: int, save_period: int) -> Any:
    """One-lane MIMO controller; its loads, submits, collects and saves record."""
    controller = _save_controller(save_period=save_period)
    controller._max_steps = max_steps
    controller._trainer.mimo_config = SimpleNamespace(single_owner_loader=True)
    controller._placement_plan = SimpleNamespace(
        copies=(LoaderCopy(0, 1, owner_rank=0, delivery_ranks=(0,), encoder_shard=0),)
    )
    calls = MagicMock()
    # Load k carries k valid tokens, so the logged counts name the update.
    controller._load_envelopes.side_effect = lambda: [
        replace(_envelope(0), mimo_role="encoder", valid_tokens=calls.load.call_count)
    ]
    calls.attach_mock(controller._load_envelopes, "load")
    calls.attach_mock(controller._trainer.submit_train_step, "submit")
    calls.attach_mock(controller._trainer.finish_train_step, "finish")
    calls.attach_mock(controller._loader_call, "loader")
    controller._trainer.submit_train_step.side_effect = lambda *args, **kwargs: [
        f"u{calls.submit.call_count}"
    ]
    controller._save_checkpoint = lambda metric: calls.save(
        controller._save_state.total_steps, controller._next_step
    )
    controller._logger = MagicMock()
    controller._checkpointer = MagicMock()
    controller._timeout = MagicMock(last_saved=False)
    controller._timeout.check_save.return_value = False
    controller.calls = calls
    return controller


def _recorded_calls(controller: Any) -> list[tuple[Any, ...]]:
    return [
        (name, kwargs["step"], kwargs["previous_step"])
        if name == "submit"
        else (name, *args)
        for name, args, kwargs in controller.calls.mock_calls
    ]


def _run_calls(controller: Any) -> list[tuple[Any, ...]]:
    with patch("nemo_rl.algorithms.sft_v2.shutdown_telemetry"):
        controller.run()
    return _recorded_calls(controller)


def test_mimo_steps_ahead_of_each_update_but_not_of_a_save() -> None:
    controller = _mimo_run_controller(max_steps=3, save_period=2)

    assert _run_calls(controller) == [
        ("load",),
        ("submit", 1, None),
        # Update 2 is loaded and submitted while update 1 trains, behind it.
        ("load",),
        ("submit", 2, 1),
        ("finish", ["u1"]),
        ("loader", "commit_sft_batch"),
        # Update 2 saves and update 3 is the last: nothing runs ahead of them.
        ("finish", ["u2"]),
        ("loader", "commit_sft_batch"),
        ("save", 2, None),
        ("load",),
        ("submit", 3, None),
        ("finish", ["u3"]),
        ("loader", "commit_sft_batch"),
        ("save", 3, None),
        ("loader", "close_sft_dataloader"),
    ]
    logged = [entry.args[0] for entry in controller._logger.log_metrics.call_args_list]
    assert [metrics["valid_tokens"] for metrics in logged] == [1, 2, 3]
    # queue_depth is the step-ahead depth: 2 only while an update is queued.
    assert [metrics["queue_depth"] for metrics in logged] == [2, 1, 1]


def test_mimo_loads_no_update_past_the_last_without_checkpointing() -> None:
    controller = _mimo_run_controller(max_steps=2, save_period=10)
    controller._master_config.checkpointing["enabled"] = False

    assert _run_calls(controller).count(("load",)) == 2


def test_non_mimo_never_steps_ahead() -> None:
    controller = _save_controller(enabled=False)
    controller._max_steps = 3
    controller._timeout = MagicMock(last_saved=False)

    controller._run_train_step()

    # Its FLOPs are counted per submitted update, and validation calls the workers.
    assert controller._next_step is None
    assert controller._load_envelopes.call_count == 1


def test_mimo_deadline_ends_the_update_in_flight_then_saves() -> None:
    controller = _mimo_run_controller(max_steps=5, save_period=10)

    def check_save() -> bool:
        # The deadline fires after update 1, while update 2 is in flight.
        fired = controller._save_state.total_steps == 1
        controller._timeout.last_saved |= fired
        return fired

    controller._timeout.check_save.side_effect = check_save
    calls = _run_calls(controller)

    assert calls.count(("load",)) == 2
    assert calls[-2:] == [("save", 2, None), ("loader", "close_sft_dataloader")]


def test_mimo_lookahead_blocks_end_at_saves_and_wait_for_a_deadline() -> None:
    controller = _mimo_run_controller(max_steps=7, save_period=3)
    controller._lookahead_balance_updates = 4
    reads = []
    load = controller._load_envelopes.side_effect
    controller._load_envelopes.side_effect = lambda: (
        reads.append(controller._next_load_updates()) or load()
    )

    def check_save() -> bool:
        # The deadline fires after update 4, inside the block of updates 4-6.
        fired = controller._save_state.total_steps == 4
        controller._timeout.last_saved |= fired
        return fired

    controller._timeout.check_save.side_effect = check_save
    calls = _run_calls(controller)

    # Blocks of 4 end at the save after update 3; the deadline save after 6.
    assert reads == [3, 0, 0, 3, 0, 0]
    assert [call for call in calls if call[0] == "save"] == [
        ("save", 3, None),
        ("save", 6, None),
    ]


def test_mimo_validation_runs_with_no_update_in_flight() -> None:
    controller = _mimo_run_controller(max_steps=3, save_period=10)
    controller._master_config.sft.val_period = 1
    controller._log_validation = lambda: controller.calls.validate(
        controller._next_step
    )

    calls = _run_calls(controller)

    validations = [entry for entry in calls if entry[0] == "validate"]
    assert validations == [("validate", None)] * 3


def test_mimo_collect_failure_releases_both_batches_and_keeps_the_error() -> None:
    controller = _mimo_run_controller(max_steps=3, save_period=10)
    controller._trainer.finish_train_step.side_effect = RuntimeError("worker died")

    with pytest.raises(RuntimeError, match="worker died"):
        _run_calls(controller)

    # Update 2 was submitted behind update 1; the abort drains both owner slots.
    assert _recorded_calls(controller) == [
        ("load",),
        ("submit", 1, None),
        ("load",),
        ("submit", 2, 1),
        ("finish", ["u1"]),
        ("loader", "abort_sft_batch"),
        ("loader", "close_sft_dataloader"),
    ]


def test_loader_dispatch_carries_the_controller_trace() -> None:
    controller = _controller()
    controller._master_config = SimpleNamespace(
        sft=SimpleNamespace(only_unmask_final=False),
        policy={"make_sequence_length_divisible_by": 1},
    )
    controller._placement_plan = SimpleNamespace(logical_world_size=2, copies=[0, 1])
    controller._trainer.worker_group.run_all_workers_single_data.return_value = [
        object(),
        object(),
    ]
    carrier = {"traceparent": "00-" + "1" * 32 + "-" + "2" * 16 + "-01"}

    with (
        patch(
            "nemo_rl.algorithms.sft_v2.trace_context_kwargs",
            return_value={TRACE_CARRIER_KWARG: carrier},
        ),
        patch(
            "nemo_rl.algorithms.sft_v2.ray.get",
            return_value=[_envelope(0), _envelope(1)],
        ),
    ):
        _ACTOR_CLS._load_envelopes(controller)

    kwargs = (
        controller._trainer.worker_group.run_all_workers_single_data.call_args.kwargs
    )
    assert kwargs[TRACE_CARRIER_KWARG] == carrier


@pytest.mark.parametrize(("step", "is_final"), [(10, False), (25, True)])
def test_save_checkpoint_uses_policy_signature_and_terminal_step(
    tmp_path: Path, step: int, is_final: bool
) -> None:
    controller = _save_controller()
    controller._save_state.total_steps = step
    # Enforce the public signature so removed or missing keywords fail this test.
    controller._trainer = create_autospec(Policy, instance=True)
    controller._placement_plan = SimpleNamespace(logical_world_size=2, copies=[0, 1])
    controller._loader_state_dicts = MagicMock(return_value=[{}, {}])
    controller._checkpointer = MagicMock()
    controller._checkpointer.init_tmp_checkpoint.return_value = str(tmp_path)
    controller._checkpointer.save_optimizer = True
    order = MagicMock()
    order.attach_mock(controller._trainer.finalize_async_save, "finalize")
    order.attach_mock(controller._checkpointer.begin_finalization, "begin")

    controller._save_checkpoint({})

    controller._trainer.save_checkpoint.assert_called_once_with(
        weights_path=str(tmp_path / "policy" / "weights"),
        optimizer_path=str(tmp_path / "policy" / "optimizer"),
        tokenizer_path=str(tmp_path / "policy" / "tokenizer"),
        is_final_checkpoint=is_final,
    )
    # The finalize runs here, before the next update reaches a worker.
    assert order.mock_calls == [call.finalize(), call.begin(str(tmp_path))]


def test_should_save_evaluates_the_given_step_not_the_completed_one() -> None:
    controller = _save_controller(ft_save_period=4)
    controller._save_state.total_steps = 3

    assert not controller._should_save(save_by_timeout=False, step=5)
    for step in (4, 10, 25):  # ft_save_period, save_period, final step
        assert controller._should_save(save_by_timeout=False, step=step)
    controller._save_state.total_steps = 10
    assert not controller._should_save(save_by_timeout=False, step=11)


def _deferred_save_controller(tmp_path: Path) -> object:
    controller = _save_controller()
    controller._save_state.total_steps = 10
    controller._defer_checkpoint_finalize = True
    controller._trainer = create_autospec(Policy, instance=True)
    controller._placement_plan = SimpleNamespace(logical_world_size=2, copies=[0, 1])
    controller._loader_state_dicts = MagicMock(return_value=[{}, {}])
    controller._checkpointer = MagicMock()
    controller._checkpointer.init_tmp_checkpoint.return_value = str(tmp_path)
    controller._checkpointer.save_optimizer = True
    return controller


def test_save_checkpoint_finalizes_in_line_by_default(tmp_path: Path) -> None:
    controller = _deferred_save_controller(tmp_path)
    controller._defer_checkpoint_finalize = False
    order = MagicMock()
    order.attach_mock(controller._trainer.finalize_async_save, "finalize")
    order.attach_mock(controller._checkpointer.begin_finalization, "publish")

    controller._save_checkpoint({})

    assert order.mock_calls == [call.finalize(), call.publish(str(tmp_path))]
    assert controller._pending_checkpoint_path is None


def test_deferred_save_leaves_the_checkpoint_pending(tmp_path: Path) -> None:
    controller = _deferred_save_controller(tmp_path)

    controller._save_checkpoint({})

    controller._trainer.save_checkpoint.assert_called_once()
    controller._trainer.finalize_async_save.assert_not_called()
    controller._checkpointer.begin_finalization.assert_not_called()
    assert controller._pending_checkpoint_path == str(tmp_path)


def test_pending_save_publishes_only_after_a_successful_poll(tmp_path: Path) -> None:
    controller = _deferred_save_controller(tmp_path)
    controller._pending_checkpoint_path = str(tmp_path)
    controller._trainer.poll_async_save.side_effect = [False, True]

    # Writes still running: training continues, nothing is published.
    controller._finish_pending_save(blocking=False)
    controller._checkpointer.begin_finalization.assert_not_called()
    assert controller._pending_checkpoint_path == str(tmp_path)

    controller._finish_pending_save(blocking=False)
    controller._checkpointer.begin_finalization.assert_called_once_with(str(tmp_path))
    assert controller._pending_checkpoint_path is None
    controller._trainer.finalize_async_save.assert_not_called()

    # Nothing pending: no further worker calls.
    controller._finish_pending_save(blocking=False)
    assert controller._trainer.poll_async_save.call_count == 2


def test_blocking_finish_waits_for_the_write_then_publishes(tmp_path: Path) -> None:
    controller = _deferred_save_controller(tmp_path)
    controller._pending_checkpoint_path = str(tmp_path)
    order = MagicMock()
    order.attach_mock(controller._trainer.finalize_async_save, "finalize")
    order.attach_mock(controller._checkpointer.begin_finalization, "publish")

    controller._finish_pending_save(blocking=True)

    assert order.mock_calls == [call.finalize(), call.publish(str(tmp_path))]
    controller._trainer.poll_async_save.assert_not_called()
    assert controller._pending_checkpoint_path is None


def test_next_save_publishes_the_pending_one_first(tmp_path: Path) -> None:
    controller = _deferred_save_controller(tmp_path)
    previous = str(tmp_path / "tmp_step_5")
    controller._pending_checkpoint_path = previous
    order = MagicMock()
    order.attach_mock(controller._trainer.finalize_async_save, "finalize")
    order.attach_mock(controller._checkpointer.begin_finalization, "publish")
    order.attach_mock(controller._trainer.save_checkpoint, "save")

    controller._save_checkpoint({})

    assert [c[0] for c in order.mock_calls] == ["finalize", "publish", "save"]
    assert order.mock_calls[1] == call.publish(previous)
    assert controller._pending_checkpoint_path == str(tmp_path)


def test_run_polls_before_each_step_and_finalizes_at_exit() -> None:
    controller = _save_controller()
    controller._max_steps = 3
    controller._logger = MagicMock()
    controller._checkpointer = MagicMock()
    controller._close_loaders = MagicMock()
    controller._save_checkpoint = MagicMock()
    controller._timeout = MagicMock()
    controller._timeout.check_save.return_value = False
    controller._finish_pending_save = MagicMock()
    order = MagicMock()
    order.attach_mock(controller._finish_pending_save, "finish")

    def advance() -> dict[str, Any]:
        order.step()
        controller._save_state.total_steps += 1
        return {}

    controller._run_train_step = MagicMock(side_effect=advance)
    with patch("nemo_rl.algorithms.sft_v2.shutdown_telemetry"):
        controller.run()

    assert order.mock_calls == [
        call.finish(blocking=False),
        call.step(),
        call.finish(blocking=False),
        call.step(),
        call.finish(blocking=False),
        call.step(),
        call.finish(blocking=True),
        # Teardown's publish; a no-op once the exit path has published.
        call.finish(blocking=True),
    ]


def _failing_run_controller(tmp_path: Path) -> object:
    """Deferred-save controller whose step after a pending save raises."""
    controller = _deferred_save_controller(tmp_path)
    controller._pending_checkpoint_path = str(tmp_path)
    # The step-10 save is pending; step 11 then raises.
    controller._max_steps = controller._save_state.total_steps + 1
    controller._logger = MagicMock()
    controller._close_loaders = MagicMock()
    controller._timeout = MagicMock()
    controller._run_train_step = MagicMock(
        side_effect=RuntimeError("injected train failure")
    )
    # The writes are still running at the step's poll.
    controller._trainer.poll_async_save.return_value = False
    return controller


def test_run_failure_still_publishes_the_pending_save(tmp_path: Path) -> None:
    controller = _failing_run_controller(tmp_path)
    order = MagicMock()
    order.attach_mock(controller._trainer.finalize_async_save, "finalize")
    order.attach_mock(controller._checkpointer.begin_finalization, "publish")
    order.attach_mock(controller._checkpointer.shutdown, "close")

    with (
        patch("nemo_rl.algorithms.sft_v2.shutdown_telemetry"),
        pytest.raises(RuntimeError, match="injected train failure"),
    ):
        controller.run()

    # Published before checkpoint close, which joins the rename.
    assert order.mock_calls == [
        call.finalize(),
        call.publish(str(tmp_path)),
        call.close(),
    ]
    assert controller._pending_checkpoint_path is None


def test_failed_teardown_publish_does_not_mask_the_run_failure(
    tmp_path: Path,
) -> None:
    controller = _failing_run_controller(tmp_path)
    controller._trainer.finalize_async_save.side_effect = RuntimeError(
        "injected finalize failure"
    )

    with (
        patch("nemo_rl.algorithms.sft_v2.shutdown_telemetry"),
        pytest.raises(RuntimeError, match="injected train failure"),
        pytest.warns(UserWarning, match="pending checkpoint publish failed"),
    ):
        controller.run()

    controller._checkpointer.begin_finalization.assert_not_called()
    controller._checkpointer.shutdown.assert_called_once()


def test_checkpoint_metric_tags_the_configured_train_metric() -> None:
    controller = _save_controller(metric_name="train:loss")

    assert controller._checkpoint_metric({"loss": 1.5, "grad_norm": 0.5}) == {
        "train:loss": 1.5
    }
    # CheckpointManager looks the value up under the full prefixed name.
    assert _save_controller()._checkpoint_metric({"loss": 1.5}) == {}


def test_checkpoint_metric_rejects_a_metric_no_step_produces() -> None:
    controller = _save_controller(metric_name="train:accuracy")

    # Every step reports the same keys, so a name that misses once misses
    # always -- fail on step 1 rather than at the first checkpoint.
    with pytest.raises(ValueError, match="did not produce"):
        controller._checkpoint_metric({"loss": 1.5})


@pytest.mark.parametrize(
    ("config_overrides", "message"),
    [
        ({"data_overrides": {"backend": "hf"}}, "requires data.backend=energon"),
        (
            {"policy_overrides": {"megatron_cfg": {"enabled": False}}},
            "only the Megatron policy",
        ),
        (
            {"policy_overrides": {"sequence_packing": {"enabled": True}}},
            "fixed batching",
        ),
        (
            {"policy_overrides": {"dynamic_batching": {"enabled": True}}},
            "fixed batching",
        ),
        (
            {"sft_overrides": {"defer_async_checkpoint_finalize": True}},
            "requires policy.megatron_cfg.checkpoint.async_save",
        ),
        (
            {
                "sft_overrides": {"defer_async_checkpoint_finalize": True},
                "policy_overrides": {
                    "megatron_cfg": {"checkpoint": {"async_save": False}}
                },
            },
            "requires policy.megatron_cfg.checkpoint.async_save",
        ),
        (
            {"sft_overrides": {"val_period": 10}},
            "data.validation is null",
        ),
        (
            {"sft_overrides": {"defer_async_checkpoint_finalize": True}},
            "requires policy.megatron_cfg.checkpoint.async_save",
        ),
        (
            {
                "sft_overrides": {"defer_async_checkpoint_finalize": True},
                "policy_overrides": {
                    "megatron_cfg": {"checkpoint": {"async_save": False}}
                },
            },
            "requires policy.megatron_cfg.checkpoint.async_save",
        ),
        (
            {"data_overrides": {"max_input_seq_length": None}},
            "max_input_seq_length",
        ),
    ],
)
def test_setup_rejects_configs_sft_v2_cannot_run(
    config_overrides: dict[str, Any], message: str
) -> None:
    from nemo_rl.algorithms.sft_v2 import setup_sft_v2

    config = _valid_setup_config(**config_overrides)

    with pytest.raises(ValueError, match=message):
        setup_sft_v2(config, MagicMock())


def test_setup_rejects_a_validation_checkpoint_metric() -> None:
    from nemo_rl.algorithms.sft_v2 import setup_sft_v2

    with pytest.raises(ValueError, match="training metrics only"):
        setup_sft_v2(
            _valid_setup_config(metric_name="val:val_loss"),
            MagicMock(),
        )


@pytest.mark.parametrize(
    (
        "sequence_overrides",
        "dynamic_enabled",
        "megatron_overrides",
        "pad_multiple",
        "max_sequence_length",
        "message",
    ),
    [
        (
            {"fuse_loss": False},
            False,
            {},
            1,
            128,
            "Energon packing requires sequence_packing enabled with fuse_loss.",
        ),
        (
            {"algorithm": "unknown"},
            False,
            {},
            1,
            128,
            "Energon SFT requires a supported packing algorithm.",
        ),
        (
            {},
            True,
            {},
            1,
            128,
            "Energon packing does not support dynamic batching.",
        ),
        (
            {},
            False,
            {},
            4,
            130,
            "Energon packing requires max_input_seq_length to be divisible by make_sequence_length_divisible_by.",
        ),
        (
            {},
            False,
            {"tensor_model_parallel_size": 2, "sequence_parallel": True},
            1,
            128,
            "Energon packing requires make_sequence_length_divisible_by to be a multiple of 2.",
        ),
    ],
)
def test_setup_rejects_invalid_energon_packing_config(
    sequence_overrides: dict[str, Any],
    dynamic_enabled: bool,
    megatron_overrides: dict[str, Any],
    pad_multiple: int,
    max_sequence_length: int,
    message: str,
) -> None:
    from nemo_rl.algorithms.sft_v2 import setup_sft_v2

    sequence_packing = {
        "enabled": True,
        "fuse_loss": True,
        "algorithm": "greedy_knapsack",
    }
    sequence_packing.update(sequence_overrides)
    config = _valid_setup_config(
        data_overrides={
            "max_input_seq_length": max_sequence_length,
            "energon": EnergonLoaderConfig(
                model_family="qwen",
                task_encoder={
                    "packing": {
                        "name": sequence_packing["algorithm"],
                        "buffer_size": 64,
                        "options": {},
                    }
                },
            ),
        },
        policy_overrides={
            "megatron_cfg": megatron_overrides,
            "sequence_packing": sequence_packing,
            "dynamic_batching": {"enabled": dynamic_enabled},
        },
    )
    config.policy["make_sequence_length_divisible_by"] = pad_multiple

    with pytest.raises(ValueError, match=re.escape(message)):
        setup_sft_v2(config, MagicMock())


@pytest.mark.parametrize("restored", [False, True])
def test_setup_loaders_passes_canonical_geometry_and_nested_packing(
    restored: bool,
) -> None:
    loader_config = EnergonLoaderConfig(
        model_family="qwen",
        task_encoder={
            "packing": {
                "name": "balanced_greedy_knapsack",
                "buffer_size": 64,
                "options": {"max_sequences_per_bin": 16, "balanced_knapsack_delta": 2},
            }
        },
    )
    controller = object.__new__(_ACTOR_CLS)
    controller._master_config = SimpleNamespace(
        data={
            "max_input_seq_length": 128,
            "energon": loader_config,
        },
        policy={
            "train_global_batch_size": 4,
            "sequence_packing": {
                "algorithm": "balanced_greedy_knapsack",
                "max_sequences_per_bin": 16,
            },
            "make_sequence_length_divisible_by": 8,
        },
        sft=SimpleNamespace(only_unmask_final=False),
    )
    controller._placement_plan = SimpleNamespace(
        logical_world_size=2,
        copies=[
            LoaderCopy(rank, 2, owner_rank=rank, delivery_ranks=(rank,))
            for rank in range(2)
        ],
        placement_hash="placement",
    )
    controller._train_cluster = MagicMock()
    controller._train_cluster.world_size.return_value = 2
    controller._loader_states = [{"shard": 0}, {"shard": 1}] if restored else None
    controller._tracer = None
    controller._trainer = MagicMock(mimo_config=None)
    futures = [object(), object()]
    controller._trainer.worker_group.run_all_workers_single_data.return_value = futures
    controller._trainer.worker_group.run_all_workers_multiple_data.return_value = (
        futures
    )

    with patch("nemo_rl.algorithms.sft_v2.ray.get", return_value=[True, True]):
        controller._setup_loaders()

    if restored:
        call_kwargs = controller._trainer.worker_group.run_all_workers_multiple_data.call_args.kwargs
        assert call_kwargs["restored_state"] == controller._loader_states
        kwargs = call_kwargs["common_kwargs"]
    else:
        kwargs = controller._trainer.worker_group.run_all_workers_single_data.call_args.kwargs
    assert kwargs["data_config"]["energon"] is loader_config
    assert kwargs["batch_size"] == 2
    assert kwargs["max_sequence_length"] == 128
    assert kwargs["sequence_length_pad_multiple"] == 8
    assert (
        not {
            "packing_algorithm",
            "max_sequences_per_bin",
        }
        & kwargs.keys()
    )

    assert kwargs["data_config"] is controller._master_config.data
    assert "packing_algorithm" not in kwargs
    assert "max_sequences_per_bin" not in kwargs


@pytest.mark.parametrize(
    ("megatron_overrides", "policy_multiple", "message"),
    [
        ({"context_parallel_size": 2}, 2, "multiple of 4"),
        (
            {
                "moe_token_dispatcher_type": "flex",
                "moe_flex_dispatcher_backend": "hybridep",
            },
            1,
            "HybridEP",
        ),
        (
            {"fp8_cfg": {"enabled": True, "fp8_recipe": "blockwise"}},
            1,
            "FP8 packed-token alignment",
        ),
    ],
)
def test_setup_rejects_unsupported_energon_packing_layouts(
    megatron_overrides: dict[str, Any], policy_multiple: int, message: str
) -> None:
    from nemo_rl.algorithms.sft_v2 import setup_sft_v2

    config = _valid_setup_config(
        data_overrides={
            "max_input_seq_length": 130,
            "energon": EnergonLoaderConfig(
                model_family="qwen",
                task_encoder={
                    "packing": {
                        "name": "greedy_knapsack",
                        "buffer_size": 64,
                        "options": {},
                    }
                },
            ),
        },
        policy_overrides={
            "megatron_cfg": megatron_overrides,
            "sequence_packing": {
                "enabled": True,
                "fuse_loss": True,
                "algorithm": "greedy_knapsack",
            },
        },
    )
    config.policy["make_sequence_length_divisible_by"] = policy_multiple

    with pytest.raises(ValueError, match=message):
        setup_sft_v2(config, MagicMock())


class _ClusterCreated(Exception):
    pass


def _het_setup_config(*, segment_size: int | None = None) -> SimpleNamespace:
    config = _valid_setup_config()
    config.cluster = ClusterConfig(
        num_nodes=2, gpus_per_node=4, segment_size=segment_size
    )
    config.policy["tokenizer"] = {}
    return config


def _patch_het_cluster(monkeypatch: Any, created: dict[str, Any]) -> None:
    def create_cluster(**kwargs: Any) -> None:
        created.update(kwargs)
        raise _ClusterCreated

    probe = MagicMock()
    probe.get_latest_checkpoint_path.return_value = None
    probe.get_resume_paths.return_value = (None, None)
    monkeypatch.setattr(
        "nemo_rl.algorithms.sft_v2.CheckpointManager", MagicMock(return_value=probe)
    )
    monkeypatch.setattr(
        "nemo_rl.algorithms.sft_v2.get_node_block_counts",
        lambda: {0: 1, 1: 1},
    )
    monkeypatch.setattr("nemo_rl.algorithms.sft_v2.RayVirtualCluster", create_cluster)


def test_setup_pins_nodes_to_node_blocks(monkeypatch: Any) -> None:
    from nemo_rl.algorithms.sft_v2 import setup_sft_v2

    created: dict[str, Any] = {}
    _patch_het_cluster(monkeypatch, created)

    with pytest.raises(_ClusterCreated):
        setup_sft_v2(_het_setup_config(), MagicMock())

    assert created["node_resource_constraints"] == [
        {"node_block_0": 0.001},
        {"node_block_1": 0.001},
    ]


def test_setup_rejects_segment_size_with_node_blocks(monkeypatch: Any) -> None:
    from nemo_rl.algorithms.sft_v2 import setup_sft_v2

    created: dict[str, Any] = {}
    _patch_het_cluster(monkeypatch, created)

    with pytest.raises(ValueError, match="segment_size must be null"):
        setup_sft_v2(_het_setup_config(segment_size=1), MagicMock())
    assert created == {}


def test_restore_rejects_changed_placement() -> None:
    from nemo_rl.algorithms.sft_v2 import _restore_save_state

    with pytest.raises(ValueError, match="placement changed"):
        _restore_save_state(
            {"placement_hash": "old", "total_steps": 3}, placement_hash="new"
        )


def test_mimo_topology_mapper_accepts_only_default() -> None:
    assert _validate_mimo_topology_mapper("default") is None

    with pytest.raises(ValueError, match="topology_mapper='default'"):
        _validate_mimo_topology_mapper("custom")


def test_owner_results_follow_placement_order() -> None:
    controller = object.__new__(_ACTOR_CLS)
    controller._trainer = SimpleNamespace(mimo_config=object())
    controller._train_cluster = MagicMock()
    controller._train_cluster.world_size.return_value = 5
    controller._placement_plan = SimpleNamespace(
        copies=(SimpleNamespace(owner_rank=4), SimpleNamespace(owner_rank=0))
    )

    ordered = controller._ordered_owner_results(
        ["encoder", None, None, None, "language"], operation="test"
    )

    assert ordered == ["language", "encoder"]


def test_ordinary_loader_rpc_still_targets_replica_leaders() -> None:
    controller = _controller()
    controller._trainer.worker_group = MagicMock()
    controller._loader_call = _ACTOR_CLS._loader_call.__get__(controller)
    with patch("nemo_rl.algorithms.sft_v2.ray.get", return_value=[None, None]):
        controller._loader_call("commit_sft_batch")
    from nemo_rl.distributed.named_sharding import REPLICATED_AXES

    controller._trainer.worker_group.run_all_workers_single_data.assert_called_once_with(
        "commit_sft_batch", run_rank_0_only_axes=list(REPLICATED_AXES)
    )


def test_mimo_local_data_plane_needs_a_partition_for_the_next_batch() -> None:
    from nemo_rl.algorithms.sft_v2 import setup_sft_v2

    config = _valid_setup_config(
        policy_overrides={
            "megatron_cfg": {"mimo": {"parallelism": {}, "single_owner_loader": False}}
        }
    )
    config.data_plane = LocalDataPlaneConfig(max_partitions=1)
    config.data["energon"].topology_mapper = "default"
    config.data["energon"].task_encoder.packing = object()
    config.policy["train_micro_batch_size"] = 1
    with pytest.raises(ValueError, match="max_partitions must be at least 2; got 1"):
        setup_sft_v2(config, MagicMock())


@pytest.mark.parametrize(("num_nodes", "language_ranks"), [(5, 16), (17, 64)])
def test_mimo_rank_spans_allow_one_vision_gpu_on_last_node(num_nodes, language_ranks):
    from nemo_rl.algorithms.sft_v2 import setup_sft_v2

    parallelism = {
        "module_parallelisms": {
            "language": {
                "tensor_model_parallel_size": 1,
                "context_parallel_size": language_ranks,
                "pipeline_model_parallel_size": 1,
                "data_parallel_size": 1,
                "rank_offset": 0,
            },
            "images": {
                "tensor_model_parallel_size": 1,
                "context_parallel_size": 1,
                "pipeline_model_parallel_size": 1,
                "data_parallel_size": 1,
                "rank_offset": language_ranks,
            },
        }
    }
    config = _valid_setup_config(
        sft_overrides={"max_num_steps": 1, "max_num_epochs": 1},
        policy_overrides={
            "megatron_cfg": {
                "context_parallel_size": language_ranks,
                "mimo": {"parallelism": parallelism},
            },
            "sequence_packing": {"enabled": True, "fuse_loss": True},
        },
    )
    config.data_plane = {"impl": "transfer_queue"}
    config.data["energon"].topology_mapper = "default"
    config.data["energon"].task_encoder.packing = SimpleNamespace(
        name="greedy_knapsack",
        options=SimpleNamespace(
            max_sequence_length=128, sequence_length_pad_multiple=128
        ),
    )
    config.data["train"] = {
        "path": "/dataset",
        "split": "train",
        "virtual_epoch_length": 1,
    }
    config.policy.update(
        {
            "train_micro_batch_size": 1,
            "max_total_sequence_length": 128,
            "make_sequence_length_divisible_by": 128,
            "tokenizer": {},
        }
    )
    config.cluster = ClusterConfig(
        num_nodes=num_nodes, gpus_per_node=4, segment_size=None
    )
    checkpointer = MagicMock()
    checkpointer.get_resume_paths.return_value = (None, None)
    with (
        patch("nemo_rl.algorithms.sft_v2.CheckpointManager", return_value=checkpointer),
        patch("nemo_rl.algorithms.sft_v2.RayVirtualCluster") as cluster,
        patch(
            "nemo_rl.algorithms.sft_v2.TQPolicy",
            side_effect=RuntimeError("stop before weights"),
        ),
    ):
        with pytest.raises(RuntimeError, match="stop before weights"):
            setup_sft_v2(config, MagicMock())
    assert cluster.call_args.kwargs["bundle_ct_per_node_list"] == [4] * (
        num_nodes - 1
    ) + [1]


@pytest.mark.parametrize("gtp,egtp", [(1, 1), (2, 1), (1, 2)])
def test_mimo_weight_shards_preserve_worker_count(gtp, egtp):
    num_nodes, language_ranks = 5, 16
    from nemo_rl.algorithms.sft_v2 import setup_sft_v2

    parallelism = {
        "module_parallelisms": {
            "language": {
                "tensor_model_parallel_size": 1,
                "context_parallel_size": language_ranks // 2,
                "pipeline_model_parallel_size": 1,
                "data_parallel_size": 2 // gtp,
                "gtp_weight_remat_size": gtp,
                "expert_gtp_weight_remat_size": egtp,
                "rank_offset": 0,
            },
            "images": {
                "tensor_model_parallel_size": 1,
                "context_parallel_size": 1,
                "pipeline_model_parallel_size": 1,
                "data_parallel_size": 4,
                "rank_offset": language_ranks,
            },
        }
    }
    config = _valid_setup_config(
        sft_overrides={"max_num_steps": 1, "max_num_epochs": 1},
        policy_overrides={
            "megatron_cfg": {
                "context_parallel_size": language_ranks // 2,
                "mimo": {"parallelism": parallelism},
                "model_overrides": {
                    "gtp_weight_remat_size": gtp,
                    "expert_gtp_weight_remat_size": egtp,
                },
            },
            "sequence_packing": {"enabled": True, "fuse_loss": True},
        },
    )
    config.data_plane = {"impl": "transfer_queue"}
    config.data["energon"].topology_mapper = "default"
    config.data["energon"].task_encoder.packing = SimpleNamespace(
        name="greedy_knapsack",
        options=SimpleNamespace(
            max_sequence_length=128, sequence_length_pad_multiple=128
        ),
    )
    config.data["train"] = {
        "path": "/dataset",
        "split": "train",
        "virtual_epoch_length": 1,
    }
    config.policy.update(
        {
            "train_micro_batch_size": 1,
            "max_total_sequence_length": 128,
            "make_sequence_length_divisible_by": 128,
            "tokenizer": {},
        }
    )
    config.cluster = ClusterConfig(
        num_nodes=num_nodes, gpus_per_node=4, segment_size=None
    )
    checkpointer = MagicMock()
    checkpointer.get_resume_paths.return_value = (None, None)
    with (
        patch("nemo_rl.algorithms.sft_v2.get_node_block_counts", return_value=[]),
        patch("nemo_rl.algorithms.sft_v2.CheckpointManager", return_value=checkpointer),
        patch("nemo_rl.algorithms.sft_v2.RayVirtualCluster") as cluster,
        patch(
            "nemo_rl.algorithms.sft_v2.TQPolicy",
            side_effect=RuntimeError("stop before weights"),
        ),
    ):
        with pytest.raises(RuntimeError, match="stop before weights"):
            setup_sft_v2(config, MagicMock())
    assert cluster.call_args.kwargs["bundle_ct_per_node_list"] == [4] * num_nodes


def test_max_steps_is_bounded_by_virtual_epochs() -> None:
    config = SimpleNamespace(
        sft=SimpleNamespace(max_num_steps=100, max_num_epochs=3),
        data={
            "train": {
                "path": "/dataset",
                "split": "train",
                "virtual_epoch_length": 7,
            }
        },
    )

    assert _max_train_steps(config) == 21


@pytest.mark.parametrize("pad_multiple", [0, -1])
def test_setup_rejects_nonpositive_canonical_packing_alignment(
    pad_multiple: int,
) -> None:
    from nemo_rl.algorithms.sft_v2 import setup_sft_v2

    config = _valid_setup_config(
        data_overrides={
            "energon": EnergonLoaderConfig(
                model_family="qwen",
                task_encoder={
                    "packing": {
                        "name": "greedy_knapsack",
                        "buffer_size": 64,
                        "options": {},
                    }
                },
            )
        },
        policy_overrides={"sequence_packing": {"enabled": True, "fuse_loss": True}},
    )
    config.policy["make_sequence_length_divisible_by"] = pad_multiple
    with pytest.raises(ValueError, match="to be positive"):
        setup_sft_v2(config, MagicMock())


@pytest.mark.parametrize(
    "pretrained", [None, {"format": "megatron_bridge", "path": "/checkpoint"}]
)
def test_setup_propagates_pretrained_checkpoint_before_validation(pretrained):
    from nemo_rl.algorithms.sft_v2 import setup_sft_v2

    config = _valid_setup_config(data_overrides={"backend": "invalid"})
    config.checkpointing.pretrained_checkpoint = pretrained
    with pytest.raises(ValueError, match="data.backend=energon"):
        setup_sft_v2(config, MagicMock())
    assert config.policy.get("pretrained_checkpoint") == pretrained


@pytest.mark.parametrize("dispatch_padding", [None, False, True])
def test_setup_requires_uneven_dispatch_padding_for_packed_hybridep(
    dispatch_padding: bool | None,
) -> None:
    from nemo_rl.algorithms.sft_v2 import setup_sft_v2

    overrides = (
        {}
        if dispatch_padding is None
        else {"moe_hybridep_pad_uneven_dispatch_inputs": dispatch_padding}
    )
    config = _valid_setup_config(
        data_overrides={
            "max_input_seq_length": 130,
            "energon": EnergonLoaderConfig(
                model_family="qwen",
                task_encoder={
                    "packing": {
                        "name": "greedy_knapsack",
                        "buffer_size": 64,
                        "options": {},
                    }
                },
            ),
        },
        policy_overrides={
            "megatron_cfg": {
                "moe_token_dispatcher_type": "flex",
                "moe_flex_dispatcher_backend": "hybridep",
                "model_overrides": overrides,
            },
            "sequence_packing": {
                "enabled": True,
                "fuse_loss": True,
                "algorithm": "greedy_knapsack",
            },
        },
    )
    config.policy["make_sequence_length_divisible_by"] = 4
    # A padded HybridEP request reaches the existing alignment check after this gate.
    message = (
        "max_input_seq_length to be divisible"
        if dispatch_padding
        else "moe_hybridep_pad_uneven_dispatch_inputs=true"
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        setup_sft_v2(config, MagicMock())


def test_setup_keeps_policy_pretrained_checkpoint_when_checkpointing_is_null():
    from nemo_rl.algorithms.sft_v2 import setup_sft_v2

    existing = {"format": "megatron_bridge", "path": "/policy-level"}
    config = _valid_setup_config(data_overrides={"backend": "invalid"})
    config.policy["pretrained_checkpoint"] = existing
    config.checkpointing.pretrained_checkpoint = None
    with pytest.raises(ValueError, match="data.backend=energon"):
        setup_sft_v2(config, MagicMock())
    assert config.policy["pretrained_checkpoint"] == existing


def test_setup_charges_the_placement_wait_to_cluster_init() -> None:
    """The placement wait is charged to cluster_init, not policy_init (fake clock gives exact phases)."""
    from nemo_rl.algorithms import sft_v2

    calls: list[str] = []
    clock = {"t": 0.0}

    def advance(label: str, seconds: float, result: Any = None):
        def _advance(*args: Any, **kwargs: Any) -> Any:
            calls.append(label)
            clock["t"] += seconds
            return result

        return _advance

    cluster = MagicMock()
    cluster.get_placement_groups.side_effect = advance("placement", 7.0)
    probe = MagicMock()
    probe.get_latest_checkpoint_path.return_value = None
    probe.load_training_info.return_value = None
    probe.get_resume_paths.return_value = (None, None)

    with (
        patch.object(sft_v2, "time", SimpleNamespace(monotonic=lambda: clock["t"])),
        patch.object(sft_v2, "set_seed"),
        patch.object(sft_v2, "CheckpointManager", return_value=probe),
        patch.object(
            sft_v2, "prepare_segment_topology", return_value=(None, None, None)
        ),
        patch.object(sft_v2, "RayVirtualCluster", return_value=cluster),
        patch.object(
            sft_v2,
            "TQPolicy",
            side_effect=advance("policy", 3.0, MagicMock(mimo_config=None)),
        ),
        patch.object(sft_v2, "resolve_topology_mapper") as resolve_mapper,
        patch.object(sft_v2, "NLLLossFn"),
        patch.object(sft_v2, "_restore_save_state"),
        patch.object(sft_v2, "_max_train_steps", return_value=10),
    ):
        resolve_mapper.return_value.map.return_value = SimpleNamespace(
            logical_world_size=4, placement_hash="hash"
        )
        actor_args = sft_v2.setup_sft_v2(_valid_setup_config(), MagicMock())

    assert calls == ["placement", "policy"], (
        f"the placement wait must be taken before the policy build, got {calls}"
    )
    timing = actor_args.setup_timing
    assert timing.cluster_init_time_s == 7.0
    assert timing.policy_init_time_s == 3.0, (
        "policy_init must cover the policy build alone, not the placement wait"
    )
    assert timing.total_setup_time_s == 10.0


@pytest.mark.parametrize(
    ("expert_parallel_size", "message"),
    [
        # EP divides CP: each expert group stays inside one packed replica.
        (1, "max_input_seq_length to be divisible"),
        # EP == CP: past the padding gate to the next alignment check.
        (2, "max_input_seq_length to be divisible"),
        # EP spans two CP replicas with different packs: padding stays required.
        (4, "moe_hybridep_pad_uneven_dispatch_inputs=true"),
    ],
)
def test_mimo_hybridep_needs_dispatch_padding_only_across_replicas(
    expert_parallel_size: int, message: str
) -> None:
    from nemo_rl.algorithms.sft_v2 import setup_sft_v2

    config = _valid_setup_config(
        data_overrides={
            "max_input_seq_length": 130,
            "energon": EnergonLoaderConfig(
                model_family="qwen",
                task_encoder={
                    "packing": {
                        "name": "greedy_knapsack",
                        "buffer_size": 64,
                        "options": {},
                    }
                },
            ),
        },
        policy_overrides={
            "megatron_cfg": {
                "context_parallel_size": 2,
                "expert_model_parallel_size": expert_parallel_size,
                "expert_tensor_parallel_size": 1,
                "moe_token_dispatcher_type": "flex",
                "moe_flex_dispatcher_backend": "hybridep",
                "model_overrides": {"moe_hybridep_pad_uneven_dispatch_inputs": False},
                "mimo": {"parallelism": {"module_parallelisms": {}}},
            },
            "sequence_packing": {
                "enabled": True,
                "fuse_loss": True,
                "algorithm": "greedy_knapsack",
            },
        },
    )
    config.data_plane = {"impl": "transfer_queue"}
    config.data["energon"].topology_mapper = "default"
    config.policy["train_micro_batch_size"] = 1
    config.policy["make_sequence_length_divisible_by"] = 4
    with pytest.raises(ValueError, match=re.escape(message)):
        setup_sft_v2(config, MagicMock())


@pytest.mark.mcore
@pytest.mark.parametrize(
    ("recipe", "needs_padding"),
    [
        ("vlm_sft-mimo-nm4-19n4g-512k.yaml", False),
        ("vlm_sft-mimo-nm4-36n4g-512k.yaml", False),
        ("vlm_sft-mimo-nm4-144n4g-512llm-512k.yaml", False),
        # EP16 spans four CP4 replicas.
        ("vlm_sft-mimo-nm4-5n4g-2k-smoke.yaml", True),
    ],
)
def test_mimo_recipes_meet_driver_and_worker_padding_guards(
    recipe: str, needs_padding: bool
) -> None:
    from omegaconf import OmegaConf

    from nemo_rl.algorithms.sft_v2 import MasterConfig, setup_sft_v2

    # HybridEP imports optional MCore dependencies.
    from nemo_rl.models.megatron.hybridep import configure_hybridep_packed_input_padding
    from nemo_rl.utils.config import load_config, register_omegaconf_resolvers

    register_omegaconf_resolvers()
    recipe_dir = Path(__file__).parents[3] / "examples/configs/sft_v2_tests/mimo"
    resolved = OmegaConf.to_container(load_config(recipe_dir / recipe), resolve=True)
    model_overrides = resolved["policy"]["megatron_cfg"]["model_overrides"]
    assert model_overrides["moe_hybridep_pad_uneven_dispatch_inputs"] is needs_padding
    model_overrides["moe_hybridep_pad_uneven_dispatch_inputs"] = False
    config = MasterConfig.model_validate(resolved)
    rejected = "moe_hybridep_pad_uneven_dispatch_inputs=true"

    # The driver validates the whole config before its first checkpoint read. The
    # recipes name cluster paths; the NM4 video T check reads the HF config of
    # policy.model_name, which declares no T (T=1).
    with (
        patch(
            "nemo_rl.models.megatron.nm4_video_temporal_compression."
            "_hf_config_video_temporal_patch_size",
            return_value=1,
        ),
        patch(
            "nemo_rl.algorithms.sft_v2.CheckpointManager",
            side_effect=RuntimeError("validated"),
        ),
        pytest.raises(
            (ValueError, RuntimeError),
            match=rejected if needs_padding else "validated",
        ),
    ):
        setup_sft_v2(config, MagicMock())
    with pytest.raises(ValueError, match=rejected) if needs_padding else nullcontext():
        configure_hybridep_packed_input_padding(MagicMock(), config.policy)


@pytest.mark.parametrize(
    "difference",
    [None, "source_ids", "pack_groups", "sequence_lengths", "valid_tokens"],
)
def test_independent_loaders_reject_batch_divergence(difference: str | None) -> None:
    controller = _controller()
    controller._trainer.mimo_config = SimpleNamespace(single_owner_loader=False)
    controller._placement_plan = SimpleNamespace(
        logical_world_size=1,
        copies=(
            LoaderCopy(
                logical_rank=0,
                logical_world_size=1,
                owner_rank=0,
                delivery_ranks=(0,),
                role="encoder",
                encoder_shard=0,
            ),
            LoaderCopy(
                logical_rank=0,
                logical_world_size=1,
                owner_rank=4,
                delivery_ranks=(4, 5),
                role="language",
            ),
        ),
    )
    controller._master_config.policy = {"make_sequence_length_divisible_by": 1}
    controller._master_config.sft.only_unmask_final = False
    controller._ordered_owner_results = MagicMock(
        side_effect=lambda results, **kw: results
    )
    encoder = replace(_envelope(0), mimo_role="encoder")
    language = replace(encoder, mimo_role="language")
    if difference == "pack_groups":
        language = replace(
            language, meta=replace(language.meta, tags=[{"source_ids": ["other"]}])
        )
    elif difference is not None:
        language = replace(
            language,
            **{
                difference: ("other",)
                if difference == "source_ids"
                else (99,)
                if difference == "sequence_lengths"
                else 99
            },
        )
    with patch("nemo_rl.algorithms.sft_v2.ray.get", return_value=[encoder, language]):
        if difference is not None:
            with pytest.raises(RuntimeError, match="Independent MiMo loaders diverged"):
                _ACTOR_CLS._load_envelopes(controller)
        else:
            assert _ACTOR_CLS._load_envelopes(controller) == [encoder, language]
    controller._trainer.begin_train_step.assert_not_called()


def test_independent_loader_accounting_counts_each_lane_once() -> None:
    controller = _controller()
    controller._trainer.mimo_config = SimpleNamespace(single_owner_loader=False)
    controller._placement_plan = SimpleNamespace(
        copies=[
            SimpleNamespace(delivery_ranks=(0,), role_delivery_ranks={}),
            SimpleNamespace(delivery_ranks=(4, 5, 6, 7), role_delivery_ranks={}),
        ]
    )
    encoder = replace(_envelope(0), mimo_role="encoder")
    language = replace(encoder, mimo_role="language")
    controller._load_envelopes.return_value = [encoder, language]
    metrics = controller._run_train_step()
    assert controller._save_state.consumed_samples == len(language.source_ids)
    assert metrics["valid_tokens"] == language.valid_tokens
    assert metrics["physical_packs"] == len(language.meta.sample_ids)
    call = controller._trainer.submit_train_step.call_args
    assert call.args[1] == [encoder.meta, language.meta]
    assert call.kwargs["delivery_ranks"] == [(0,), (4, 5, 6, 7)]


def test_independent_loader_resume_restores_both_owners_per_lane() -> None:
    controller = _controller()
    controller._trainer.mimo_config = SimpleNamespace(single_owner_loader=False)
    controller._train_cluster = MagicMock()
    controller._train_cluster.world_size.return_value = 4
    controller._master_config.data = {
        "max_input_seq_length": 8,
        "validation": None,
        "energon": EnergonLoaderConfig(model_family="qwen"),
    }
    controller._master_config.policy = {
        "train_global_batch_size": 2,
        "make_sequence_length_divisible_by": 1,
    }
    controller._master_config.sft.only_unmask_final = False
    controller._placement_plan = SimpleNamespace(
        logical_world_size=2,
        placement_hash="independent",
        copies=[SimpleNamespace(owner_rank=rank) for rank in [0, 2, 1, 3]],
    )
    states = controller._loader_states = [{"state": rank} for rank in [0, 2, 1, 3]]
    with patch("nemo_rl.algorithms.sft_v2.ray.get", return_value=[True] * 4):
        controller._setup_loaders()
    call = controller._trainer.worker_group.run_all_workers_multiple_data.call_args
    assert call.kwargs["restored_state"] == [states[0], states[2], states[1], states[3]]
    assert call.kwargs["common_kwargs"]["batch_size"] == 1
    assert call.kwargs["common_kwargs"]["single_owner"] is False


@pytest.mark.parametrize("owner_count", [4, 12])
@pytest.mark.parametrize("mode", ["auto", "provided"])
def test_construction_snapshot_orders_groups_capture_replay_and_restore(
    monkeypatch, tmp_path, owner_count, mode
):
    from nemo_rl.data.energon.config import EnergonConstructionSnapshotConfig
    from nemo_rl.data.energon.startup_optimizations.metadata_snapshot import (
        MetadataCapture,
    )

    controller = _controller()
    package = MetadataCapture("test-recipe").package()
    path = tmp_path / "snapshot.json"
    path.write_bytes(package.payload)
    controller._master_config.data = {
        "energon": EnergonLoaderConfig(
            model_family="qwen",
            nvdataset_cache_dir="/dataset-cache",
            construction_snapshot=EnergonConstructionSnapshotConfig(
                mode=mode,
                recipe_identity="test-recipe",
                path=str(path) if mode == "provided" else None,
                sha256=package.sha256 if mode == "provided" else None,
                timeout_seconds=17,
            ),
        ),
    }
    ranks = list(reversed(range(owner_count)))
    controller._placement_plan.copies = [
        SimpleNamespace(owner_rank=rank) for rank in ranks
    ]
    controller._loader_states = [{"rank_state": rank} for rank in ranks]
    group = controller._trainer.worker_group
    events = []
    ref = object()

    def all_workers(method, **kwargs):
        assert method == "setup_sft_dataloader_groups"
        events.append("groups submitted")
        return ["group barrier"]

    def get(value, *, timeout: float):
        assert timeout == 17
        if value == "verification barrier":
            events.append("verified")
            return None
        if value == ["group barrier"]:
            events.append("groups finished")
            return [None]
        return value

    def single_worker(method, worker_idx, **kwargs):
        if method == "verify_sft_dataloader_snapshot":
            assert mode == "provided" and worker_idx == ranks[0]
            assert kwargs["snapshot"] is ref
            assert kwargs["nvdataset_cache_dir"] == "/dataset-cache"
            events.append("verification submitted")
            return "verification barrier"
        assert method == "setup_sft_dataloader_snapshot"
        assert "groups finished" in events
        assert kwargs["setup_kwargs"]["restored_state"] == {"rank_state": worker_idx}
        assert kwargs["setup_kwargs"]["batch_size"] == 4
        assert kwargs["recipe_identity"] == "test-recipe"
        if kwargs["snapshot"] is None:
            assert mode == "auto" and worker_idx == ranks[0]
            events.append("capture")
            return package
        assert kwargs["snapshot"] is ref
        events.append("replay")
        return None

    group.run_all_workers_single_data.side_effect = all_workers
    group.run_single_worker_single_data.side_effect = single_worker
    monkeypatch.setattr("nemo_rl.algorithms.sft_v2.ray.get", get)
    put = MagicMock(return_value=ref)
    monkeypatch.setattr("nemo_rl.algorithms.sft_v2.ray.put", put)
    controller._setup_snapshot_loaders({"single_owner": True, "batch_size": 4})
    put.assert_called_once_with(package)
    groups = ["groups submitted", "groups finished"]
    if mode == "auto":
        assert events == groups + ["capture"] + ["replay"] * (owner_count - 1)
    else:
        assert events == (
            ["verification submitted", "verified"] + groups + ["replay"] * owner_count
        )


def test_construction_capture_failure_stops_replay_and_closes_owner(monkeypatch):
    from nemo_rl.data.energon.config import EnergonConstructionSnapshotConfig

    controller = _controller()
    controller._master_config.data = {
        "energon": EnergonLoaderConfig(
            model_family="qwen",
            construction_snapshot=EnergonConstructionSnapshotConfig(
                recipe_identity="id"
            ),
        ),
    }
    controller._loader_states = None
    group = controller._trainer.worker_group
    group.run_all_workers_single_data.return_value = [None, None]
    calls = []

    def single_worker(method, worker_idx, **kwargs):
        calls.append((method, worker_idx))
        if method == "setup_sft_dataloader_snapshot":
            raise RuntimeError("capture failed")
        return None

    group.run_single_worker_single_data.side_effect = single_worker
    monkeypatch.setattr("nemo_rl.algorithms.sft_v2.ray.get", lambda value, **kw: value)
    with pytest.raises(RuntimeError, match="capture failed"):
        controller._setup_snapshot_loaders({"single_owner": True})
    assert calls == [("setup_sft_dataloader_snapshot", 0), ("close_sft_dataloader", 0)]


def test_snapshot_replay_failure_closes_all_submitted_owners(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nemo_rl.data.energon.config import EnergonConstructionSnapshotConfig
    from nemo_rl.data.energon.startup_optimizations.metadata_snapshot import (
        MetadataCapture,
    )

    controller = _controller()
    controller._master_config.data = {
        "energon": EnergonLoaderConfig(
            model_family="qwen",
            construction_snapshot=EnergonConstructionSnapshotConfig(
                mode="auto", recipe_identity="id", timeout_seconds=17
            ),
        ),
    }
    controller._loader_states = None
    group = controller._trainer.worker_group
    group.run_all_workers_single_data.return_value = ["groups"]
    package = MetadataCapture("id").package()
    cleanup_ranks = []

    def submit(method: str, *, worker_idx: int, **kwargs: Any) -> str:
        if method == "close_sft_dataloader":
            cleanup_ranks.append(worker_idx)
            return f"cleanup:{worker_idx}"
        assert method == "setup_sft_dataloader_snapshot"
        return "capture" if kwargs["snapshot"] is None else f"replay:{worker_idx}"

    def get(value: Any, *, timeout: float) -> Any:
        assert timeout == 17
        if value == "capture":
            return package
        if value == ["replay:1"]:
            raise RuntimeError("replay failed")
        if value == ["cleanup:0", "cleanup:1"]:
            raise RuntimeError("cleanup failed")
        assert value == ["groups"]

    group.run_single_worker_single_data.side_effect = submit
    monkeypatch.setattr("nemo_rl.algorithms.sft_v2.ray.get", get)
    monkeypatch.setattr("nemo_rl.algorithms.sft_v2.ray.put", lambda _: object())
    with (
        pytest.warns(UserWarning, match="cleanup failed"),
        pytest.raises(RuntimeError, match="^replay failed$"),
    ):
        controller._setup_snapshot_loaders({"single_owner": True})
    assert cleanup_ranks == [0, 1]


@pytest.mark.parametrize(
    ("invalid_stage", "error", "expected_ranks"),
    [
        ("capture", "Capture owner did not return a construction snapshot", [0]),
        ("replay", "Unexpected construction snapshot replay result", [0, 1]),
    ],
)
def test_invalid_snapshot_setup_result_closes_submitted_owners(
    invalid_stage: str,
    error: str,
    expected_ranks: list[int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nemo_rl.data.energon.config import EnergonConstructionSnapshotConfig
    from nemo_rl.data.energon.startup_optimizations.metadata_snapshot import (
        MetadataCapture,
    )

    controller = _controller()
    controller._master_config.data = {
        "energon": EnergonLoaderConfig(
            model_family="qwen",
            construction_snapshot=EnergonConstructionSnapshotConfig(
                mode="auto", recipe_identity="id"
            ),
        ),
    }
    controller._loader_states = None
    group = controller._trainer.worker_group
    group.run_all_workers_single_data.return_value = ["groups"]
    package = MetadataCapture("id").package()
    setup_ranks: list[int] = []
    cleanup_ranks: list[int] = []

    def submit(method: str, *, worker_idx: int, **kwargs: Any) -> str:
        if method == "close_sft_dataloader":
            cleanup_ranks.append(worker_idx)
            return f"cleanup:{worker_idx}"
        assert method == "setup_sft_dataloader_snapshot"
        setup_ranks.append(worker_idx)
        return "capture" if kwargs["snapshot"] is None else f"replay:{worker_idx}"

    def get(value: Any, *, timeout: float) -> Any:
        if value == "capture":
            return None if invalid_stage == "capture" else package
        if value == ["replay:1"]:
            assert invalid_stage == "replay"
            return [package]
        return value

    group.run_single_worker_single_data.side_effect = submit
    monkeypatch.setattr("nemo_rl.algorithms.sft_v2.ray.get", get)
    monkeypatch.setattr("nemo_rl.algorithms.sft_v2.ray.put", lambda _: object())
    with pytest.raises(RuntimeError, match=error):
        controller._setup_snapshot_loaders({"single_owner": True})
    assert setup_ranks == cleanup_ranks == expected_ranks


def test_invalid_provided_snapshot_fails_before_group_creation(monkeypatch, tmp_path):
    from nemo_rl.data.energon.config import EnergonConstructionSnapshotConfig
    from nemo_rl.data.energon.startup_optimizations.metadata_snapshot import (
        MetadataCapture,
    )

    controller = _controller()
    path = tmp_path / "snapshot.json"
    path.write_bytes(MetadataCapture("id").package().payload)
    controller._master_config.data = {
        "energon": EnergonLoaderConfig(
            model_family="qwen",
            construction_snapshot=EnergonConstructionSnapshotConfig(
                mode="provided", path=str(path), sha256="0" * 64, recipe_identity="id"
            ),
        ),
    }
    controller._loader_states = None
    with pytest.raises(ValueError, match="SHA256"):
        controller._setup_snapshot_loaders({"single_owner": True})
    controller._trainer.worker_group.run_all_workers_single_data.assert_not_called()
    controller._trainer.worker_group.run_single_worker_single_data.assert_not_called()


def test_stale_provided_snapshot_stops_before_groups_and_replay(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from nemo_rl.data.energon.config import EnergonConstructionSnapshotConfig
    from nemo_rl.data.energon.startup_optimizations.metadata_snapshot import (
        MetadataCapture,
    )

    controller = _controller()
    package = MetadataCapture("id").package()
    path = tmp_path / "snapshot.json"
    path.write_bytes(package.payload)
    controller._master_config.data = {
        "energon": EnergonLoaderConfig(
            model_family="qwen",
            construction_snapshot=EnergonConstructionSnapshotConfig(
                mode="provided",
                path=str(path),
                sha256=package.sha256,
                recipe_identity="id",
            ),
        ),
    }
    controller._loader_states = None
    ref = object()
    monkeypatch.setattr("nemo_rl.algorithms.sft_v2.ray.put", lambda _: ref)
    monkeypatch.setattr(
        "nemo_rl.algorithms.sft_v2.ray.get",
        MagicMock(side_effect=ValueError("Construction snapshot is stale")),
    )

    with pytest.raises(ValueError, match="Construction snapshot is stale"):
        controller._setup_snapshot_loaders({"single_owner": True})

    group = controller._trainer.worker_group
    group.run_all_workers_single_data.assert_not_called()
    submit = group.run_single_worker_single_data
    assert submit.call_count == 1
    assert submit.call_args.args == ("verify_sft_dataloader_snapshot",)
    assert submit.call_args.kwargs["worker_idx"] == 0
    assert submit.call_args.kwargs["snapshot"] is ref
