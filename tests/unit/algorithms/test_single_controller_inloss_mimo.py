# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""Production SC in-loss filtering: real imports and CPU tensors, no actors."""

import asyncio
from dataclasses import replace
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from nemo_rl.algorithms.advantage_estimator import GRPOAdvantageEstimator
from nemo_rl.algorithms.async_utils.staleness_sampler import ReadyFirstSamplerConfig
from nemo_rl.algorithms.grpo import GRPOConfig
from nemo_rl.algorithms.loss import ClippedPGLossConfig, ClippedPGLossFn
from nemo_rl.algorithms.single_controller_utils.advantage_stage import (
    AdvantageComputer,
    AdvantageRequest,
    AdvantageStageConfig,
)
from nemo_rl.algorithms.single_controller_utils.config import (
    AsyncRLConfig,
    MasterConfig,
    logprob_passes_required,
    resolve_mimo_group_multiple,
    validate_single_controller_config,
)
from nemo_rl.data_plane import KVBatchMeta
from nemo_rl.data_plane.schema import GROUP_ID_TAG
from nemo_rl.utils.checkpoint import CheckpointingConfig


@pytest.fixture
def production_sc_config():
    """Construct only CPU configuration; no checkpoint, Ray or model access.

    model_construct follows the existing SC unit-test convention: the test
    exercises full cross-section validation, not unrelated required schemas.
    Values retain the production CP16/GTP16/q16/EP64 and ready_first loss mode.
    """
    return MasterConfig.model_construct(
        grpo=GRPOConfig(
            num_prompts_per_step=128,
            num_generations_per_prompt=16,
            seq_logprob_error_threshold=2.0,
            skip_reference_policy_logprobs_calculation=True,
            async_grpo=None,
        ),
        loss_fn=ClippedPGLossConfig(
            force_on_policy_ratio=True,
            token_level_loss=True,
            seq_logprob_error_in_loss=True,
            use_importance_sampling_correction=True,
            truncated_importance_sampling_type="tis",
            truncated_importance_sampling_ratio_min=0.2,
            truncated_importance_sampling_ratio=5.0,
            reference_policy_kl_penalty=0.0,
            kl_input_clamp_value=None,
            kl_output_clamp_value=None,
            ratio_clip_max=0.28,
            use_on_policy_kl_approximation=True,
        ),
        policy={
            "train_global_batch_size": 2048,
            "draft": {"enabled": False},
            "megatron_cfg": {
                "enabled": True,
                "mtp_num_layers": 0,
                "mimo": {
                    "parallelism": {
                        "module_parallelisms": {
                            "language": {
                                "tensor_model_parallel_size": 1,
                                "context_parallel_size": 16,
                                "pipeline_model_parallel_size": 1,
                                "data_parallel_size": 4,
                                "expert_model_parallel_size": 64,
                                "gtp_weight_remat_size": 16,
                                "tensor_parallel_num_sequence_shards": 16,
                                "rank_offset": 0,
                            },
                            "images": {
                                "tensor_model_parallel_size": 1,
                                "context_parallel_size": 1,
                                "pipeline_model_parallel_size": 1,
                                "data_parallel_size": 16,
                                "expert_model_parallel_size": 1,
                                "rank_offset": 64,
                            },
                        }
                    }
                },
            },
            "generation": {
                "backend": "vllm",
                "colocated": {"enabled": False},
                "top_k": None,
                "top_p": 1.0,
                "vllm_cfg": {},
            },
        },
        async_rl=AsyncRLConfig(
            sampler=ReadyFirstSamplerConfig(),
            min_groups_for_streaming_train=128,
            max_buffered_rollouts=384,
        ),
        env={"should_use_nemo_gym": True},
        checkpointing=CheckpointingConfig.model_construct(
            enabled=False, metric_name=None
        ),
    )


def test_production_ready_first_inloss_configuration_passes(production_sc_config):
    validate_single_controller_config(production_sc_config)
    assert production_sc_config.loss_fn.seq_logprob_error_in_loss
    stage = AdvantageStageConfig.from_master_config(production_sc_config)
    assert stage.seq_logprob_error_in_loss
    assert not stage.policy_logprobs_required
    assert not stage.reference_logprobs_required


def test_mimo_step_must_fill_every_language_lane(production_sc_config):
    # DP 4 x dense GTP 16 = 64 lanes; at 16 rollouts per prompt, groups come in 4s.
    assert resolve_mimo_group_multiple(production_sc_config) == 4
    production_sc_config.grpo.num_prompts_per_step = 130
    with pytest.raises(ValueError, match="all 64 data lanes"):
        validate_single_controller_config(production_sc_config)


@pytest.mark.parametrize(
    "overrides,message",
    [
        ({"use_importance_sampling_correction": False}, "importance_sampling"),
        ({"token_level_loss": False}, "token_level_loss"),
        ({"force_on_policy_ratio": False}, "force_on_policy_ratio"),
    ],
)
def test_unqualified_modes_stay_rejected(production_sc_config, overrides, message):
    production_sc_config.loss_fn = production_sc_config.loss_fn.model_copy(
        update=overrides
    )
    with pytest.raises(ValueError, match=message):
        validate_single_controller_config(production_sc_config)


@pytest.mark.parametrize(
    "in_loss,threshold,force_ratio,kl,skip_reference,expected",
    [
        (True, 2.0, True, 0.0, True, (False, False)),
        (False, 2.0, True, 0.0, True, (True, False)),
        (False, None, True, 0.0, True, (False, False)),
        (False, None, False, 0.0, True, (True, False)),
        (True, 2.0, True, 0.1, False, (False, True)),
    ],
)
def test_shared_logprob_requirements(
    production_sc_config, in_loss, threshold, force_ratio, kl, skip_reference, expected
):
    cfg = production_sc_config
    cfg.loss_fn.seq_logprob_error_in_loss = in_loss
    cfg.loss_fn.force_on_policy_ratio = force_ratio
    cfg.loss_fn.reference_policy_kl_penalty = kl
    cfg.grpo.seq_logprob_error_threshold = threshold
    cfg.grpo.skip_reference_policy_logprobs_calculation = skip_reference
    assert logprob_passes_required(cfg, cfg.grpo) == expected


@pytest.mark.parametrize("fractional_weights", [False, True])
@pytest.mark.parametrize("force_policy_pass", [False, True])
def test_advantage_stage_keeps_pre_loss_baseline_population(
    production_sc_config, fractional_weights, force_policy_pass
):
    cfg = production_sc_config
    cfg.grpo.masked_reward_policy = "exclude"
    stage = AdvantageStageConfig.from_master_config(cfg)
    # Another consumer may request real policy logprobs; the explicit in-loss
    # flag must still prevent preliminary threshold filtering of the baseline.
    if force_policy_pass:
        stage = replace(stage, policy_logprobs_required=True)
    else:
        assert not stage.policy_logprobs_required
        assert "prev_logprobs" not in stage.input_fields()
    rewards = torch.tensor([0.0, 1.0, 3.0, -2.0, 2.0, 6.0])
    weights = (
        torch.tensor([0.25, 1.0, 0.0, 1.0, 0.5, 1.0])
        if fractional_weights
        else torch.ones(6)
    )
    tokens = torch.tensor([[0.0, 1.0, 1.0, 0.0]] * 6)
    columns = {
        "total_reward": rewards,
        "token_mask": tokens,
        "sample_mask": weights,
        "mask_sample": torch.zeros(6, dtype=torch.bool),
        "truncated": torch.zeros(6, dtype=torch.bool),
        "prev_logprobs": torch.zeros(6, 4),
        # All rows would fail threshold2 if the stage ran its legacy filter.
        "generation_logprobs": torch.full((6, 4), -4.0),
    }
    if not force_policy_pass:
        del columns["prev_logprobs"]
    written = {}

    async def get_samples(**kwargs):
        return {key: columns[key] for key in kwargs["select_fields"]}

    async def put_samples(**kwargs):
        written.update(kwargs["fields"])

    client = SimpleNamespace(get_samples=get_samples, put_samples=put_samples)
    meta = KVBatchMeta(
        partition_id="train",
        task_name="train",
        sample_ids=[f"s{i}" for i in range(6)],
        fields=list(columns),
        tags=[{GROUP_ID_TAG: "a" if i < 3 else "b"} for i in range(6)],
    )
    estimator = GRPOAdvantageEstimator(cfg.grpo.adv_estimator, cfg.loss_fn)
    result = asyncio.run(
        AdvantageComputer(client, config=stage, advantage_estimator=estimator).run(
            AdvantageRequest(meta)
        )
    )
    group_ids = torch.tensor([[0]] * 3 + [[1]] * 3)
    expected = estimator.compute_advantage(
        group_ids, rewards, tokens, valid_mask=(weights != 0).float()
    )
    torch.testing.assert_close(written["advantages"], expected)
    assert result.has_valid_training_tokens
    assert result.seq_logprob_error_metrics is None
    assert "sample_mask" not in written
    # A premature threshold mask would remove valid rows from the population.
    prematurely_filtered = estimator.compute_advantage(
        group_ids, rewards, tokens, valid_mask=torch.zeros(6)
    )
    assert not torch.allclose(expected, prematurely_filtered)


@pytest.mark.mcore
@pytest.mark.parametrize(
    "weights", [[1.0, 1.0, 0.0, 0.0], [0.25, 0.5, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
)
def test_mimo_survivor_normalization_matches_filtered_autograd(
    monkeypatch, production_sc_config, weights
):
    from megatron.bridge.training import megatron_mimo_parallel_utils

    from nemo_rl.models.policy.workers.megatron_policy_worker import (
        MegatronPolicyWorkerImpl,
    )

    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        megatron_mimo_parallel_utils, "is_current_rank_in_grid", lambda grid: True
    )
    values = torch.tensor([1.0, 3.0, 10.0, 20.0], dtype=torch.float64)
    survivors = torch.tensor(weights, dtype=torch.float64)
    parameter = torch.nn.Parameter(torch.tensor(2.0, dtype=torch.float64))
    for chunk in [slice(0, 2), slice(2, 4)]:
        ((parameter * values[chunk] * survivors[chunk]).sum() / 4).backward()
    module = SimpleNamespace(scale_gradients=lambda factor: parameter.grad.mul_(factor))
    worker = SimpleNamespace(
        mimo_runtime=SimpleNamespace(
            active_module_name="language",
            local_pg_collection=SimpleNamespace(tp_cp=SimpleNamespace(rank=lambda: 0)),
            module_to_grid_tuple=[(module, "language")],
        )
    )
    loss = ClippedPGLossFn(
        production_sc_config.loss_fn,
        seq_logprob_error_threshold=production_sc_config.grpo.seq_logprob_error_threshold,
    )
    metrics = [
        {
            "seq_logprob_error_valid_seqs": survivors.sum().item(),
            "seq_logprob_error_valid_tokens": survivors.sum().item(),
        }
    ]
    if not survivors.sum():
        with pytest.raises(RuntimeError, match="No valid response tokens"):
            MegatronPolicyWorkerImpl._normalize_in_loss_seq_filter(
                worker,
                loss,
                metrics,
                global_valid_seqs=torch.tensor(4.0),
                global_valid_toks=torch.tensor(4.0),
                eval_mode=False,
            )
        return
    MegatronPolicyWorkerImpl._normalize_in_loss_seq_filter(
        worker,
        loss,
        metrics,
        global_valid_seqs=torch.tensor(4.0),
        global_valid_toks=torch.tensor(4.0),
        eval_mode=False,
    )
    reference = torch.nn.Parameter(torch.tensor(2.0, dtype=torch.float64))
    ((reference * values * survivors).sum() / survivors.sum()).backward()
    torch.testing.assert_close(parameter.grad, reference.grad)


@pytest.mark.mcore
@pytest.mark.parametrize("role,tp_cp_rank", [("images", 0), ("language", 1)])
@pytest.mark.parametrize(
    "eval_mode,global_counts",
    [(False, (1.0, 0.75)), (True, (1.0, 0.75)), (True, (0.0, 0.0))],
)
def test_nonleader_consumes_global_survivors_without_counting_replicas(
    monkeypatch, production_sc_config, role, tp_cp_rank, eval_mode, global_counts
):
    from megatron.bridge.training import megatron_mimo_parallel_utils

    from nemo_rl.models.policy.workers.megatron_policy_worker import (
        MegatronPolicyWorkerImpl,
    )

    def reduce_counts(counts):
        torch.testing.assert_close(counts, torch.zeros(2, dtype=torch.float64))
        counts.copy_(torch.tensor(global_counts, dtype=torch.float64))

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce_counts)
    synchronize = Mock()
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    monkeypatch.setattr(
        megatron_mimo_parallel_utils,
        "is_current_rank_in_grid",
        lambda grid: grid == "active",
    )
    gradient = torch.tensor(1.0, dtype=torch.float64)
    inactive_scale = Mock()
    active = SimpleNamespace(scale_gradients=lambda factor: gradient.mul_(factor))
    inactive = SimpleNamespace(scale_gradients=inactive_scale)
    worker = SimpleNamespace(
        mimo_runtime=SimpleNamespace(
            active_module_name=role,
            local_pg_collection=SimpleNamespace(
                tp_cp=SimpleNamespace(rank=lambda: tp_cp_rank)
            ),
            module_to_grid_tuple=[
                (active, "active"),
                (inactive, "inactive"),
                (None, "active"),
            ],
        )
    )
    loss = ClippedPGLossFn(
        production_sc_config.loss_fn, seq_logprob_error_threshold=2.0
    )
    metrics, kept_sequences, kept_tokens = (
        MegatronPolicyWorkerImpl._normalize_in_loss_seq_filter(
            worker,
            loss,
            [
                {
                    "seq_logprob_error_valid_seqs": 99.0,
                    "seq_logprob_error_valid_tokens": 99.0,
                    "loss": -0.25 if global_counts[1] else 0.0,
                }
            ],
            global_valid_seqs=torch.tensor(4.0),
            global_valid_toks=torch.tensor(4.0),
            eval_mode=eval_mode,
        )
    )
    assert kept_sequences.item() == global_counts[0]
    assert kept_tokens.item() == global_counts[1]
    if eval_mode:
        synchronize.assert_not_called()
        assert gradient.item() == 1.0
    else:
        synchronize.assert_called_once()
        torch.testing.assert_close(
            gradient, torch.tensor(4 / 0.75, dtype=torch.float64)
        )
    assert metrics[0]["loss"] == pytest.approx(
        -1.0 / global_counts[1] if global_counts[1] else 0.0
    )
    inactive_scale.assert_not_called()


@pytest.mark.mcore
def test_finish_normalizes_state_and_gradients_before_optimizer(
    monkeypatch, production_sc_config
):
    from megatron.bridge.training import megatron_mimo_parallel_utils

    from nemo_rl.models.policy.workers.megatron_policy_worker import (
        MegatronPolicyWorkerImpl,
    )

    events = []
    gradient = torch.tensor(1.0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: events.append("synchronize"))

    def reduce_counts(counts):
        # Encoders consume the language lane's counts without contributing copies.
        torch.testing.assert_close(counts, torch.zeros(2, dtype=torch.float64))
        counts.copy_(torch.tensor([1.0, 2.0], dtype=torch.float64))

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce_counts)
    monkeypatch.setattr(
        megatron_mimo_parallel_utils, "is_current_rank_in_grid", lambda grid: True
    )

    def scale(factor):
        events.append("scale")
        gradient.mul_(factor)

    state = {
        "loss_fn": ClippedPGLossFn(
            production_sc_config.loss_fn, seq_logprob_error_threshold=2.0
        ),
        "mimo_losses_reduced": [
            {
                "loss": -0.5,
                "seq_logprob_error_valid_seqs": 99.0,
                "seq_logprob_error_valid_tokens": 99.0,
            }
        ],
        "global_valid_seqs": torch.tensor(4.0),
        "global_valid_toks": torch.tensor(4.0),
        "gbs": 4,
    }

    def step():
        events.append("optimizer")
        assert gradient.item() == 2.0
        assert state["global_valid_seqs"].item() == 1.0
        assert state["global_valid_toks"].item() == 2.0
        assert state["mimo_losses_reduced"][0]["loss"] == pytest.approx(-1.0)
        return True, 2.0, None

    worker = SimpleNamespace(
        mimo_runtime=SimpleNamespace(
            active_module_name="images",
            local_pg_collection=SimpleNamespace(tp_cp=SimpleNamespace(rank=lambda: 0)),
            module_to_grid_tuple=[(SimpleNamespace(scale_gradients=scale), "images")],
            schedulers={},
        ),
        optimizer=SimpleNamespace(step=step),
        _add_step_phase=lambda *args: None,
        _assemble_step_metrics=lambda **kwargs: kwargs,
    )
    worker._normalize_in_loss_seq_filter = MethodType(
        MegatronPolicyWorkerImpl._normalize_in_loss_seq_filter, worker
    )
    result = MegatronPolicyWorkerImpl._finish_train_step_body(worker, state)
    assert events == ["synchronize", "scale", "optimizer"]
    assert result["state"]["global_valid_toks"].item() == 2.0
    assert result["all_mb_metrics"] == {}
    assert worker._train_step_state is None


def test_forced_ready_first_tis_gradient_matches_detached_staleness_reference(
    production_sc_config,
):
    from nemo_rl.distributed.batched_data_dict import BatchedDataDict

    current = torch.tensor([[-1.0, -2.0]], dtype=torch.float64, requires_grad=True)
    generation = torch.tensor([[0.0, -1.5, -1.5]], dtype=torch.float64)
    advantages = torch.tensor([[0.0, 2.0, -1.0]], dtype=torch.float64)
    data = BatchedDataDict(
        {
            "token_mask": torch.tensor([[0.0, 1.0, 1.0]], dtype=torch.float64),
            "sample_mask": torch.ones(1, dtype=torch.float64),
            "generation_logprobs": generation,
            "advantages": advantages,
        }
    )
    loss = ClippedPGLossFn(
        production_sc_config.loss_fn, seq_logprob_error_threshold=2.0
    )
    actual, _ = loss(
        next_token_logprobs=current,
        data=data,
        global_valid_seqs=torch.tensor(1.0),
        global_valid_toks=torch.tensor(2.0),
    )
    actual.backward()
    reference = current.detach().clone().requires_grad_()
    staleness = (reference.detach() - generation[:, 1:]).exp().clamp(0.2, 5.0)
    expected = -(reference * advantages[:, 1:] * staleness).sum() / 2
    expected.backward()
    torch.testing.assert_close(current.grad, reference.grad)
    assert not torch.allclose(current.grad, -advantages[:, 1:] / 2)
