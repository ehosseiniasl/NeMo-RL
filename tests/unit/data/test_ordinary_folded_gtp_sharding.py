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

"""Ordinary policy token/sample ownership when CP shares GTP ranks."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from transformers import PretrainedConfig

from nemo_rl.distributed.named_sharding import GTP_WEIGHT_REMAT_AXIS
from nemo_rl.models.megatron.mimo import gtp_sequence_shards, megatron_token_sharding
from nemo_rl.models.policy import lm_policy
from nemo_rl.models.policy.tq_policy import TQPolicy


@pytest.mark.mcore
@pytest.mark.parametrize(
    "tp,pp,external_cp,gtp,q,dp",
    [
        (1, 1, 2, 4, 2, 2),
        (2, 1, 2, 4, 2, 1),
        (2, 2, 2, 4, 4, 1),
        (1, 1, 2, 64, 64, 1),
        (1, 1, 1, 64, 64, 1),
        (1, 1, 1, 16, 16, 4),
    ],
)
def test_policy_named_sharding_matches_core(tp, pp, external_cp, gtp, q, dp):
    from megatron.core.tensor_parallel.gtp_parallel_layout import GTPParallelLayout

    from nemo_rl.distributed.named_sharding import GTP_WEIGHT_REMAT_AXIS
    from nemo_rl.models.megatron.mimo import megatron_token_sharding

    module = dict(
        tensor_model_parallel_size=tp,
        pipeline_model_parallel_size=pp,
        context_parallel_size=external_cp * q,
        gtp_weight_remat_size=gtp,
        tensor_parallel_num_sequence_shards=tp * q,
        sequence_parallel=tp > 1,
    )
    world = tp * pp * external_cp * gtp * dp
    sharding = megatron_token_sharding(module, world_size=world)
    layout = GTPParallelLayout(world, tp, pp, external_cp, gtp, q)
    assert sharding.get_axis_size("data_parallel") == dp
    if gtp // q > 1:
        assert sharding.get_axis_size(GTP_WEIGHT_REMAT_AXIS) == gtp // q
    else:
        assert GTP_WEIGHT_REMAT_AXIS not in sharding.names
    for d in range(dp):
        for b in range(gtp // q):
            for p in range(pp):
                for t in range(tp):
                    coordinates = dict(
                        data_parallel=d, pipeline_parallel=p, tensor_parallel=t
                    )
                    if gtp // q > 1:
                        coordinates[GTP_WEIGHT_REMAT_AXIS] = b
                    ranks = sharding.get_ranks_by_coord(**coordinates)
                    assert list(ranks) in layout.data.get_ranks("cp")


@pytest.mark.parametrize("mimo", [False, True])
@pytest.mark.parametrize(
    "cp,gtp,q,expected_dp", [(64, 64, 64, 1), (16, 16, 16, 4), (1, 1, 1, 64)]
)
def test_policy_constructor_uses_resolved_full_folded_world(
    monkeypatch, cp, gtp, q, expected_dp, mimo
):
    config = {
        "model_name": "test/production-super-config",
        "megatron_cfg": {
            "enabled": True,
            "tensor_model_parallel_size": 1,
            "pipeline_model_parallel_size": 1,
            "context_parallel_size": cp,
            "expert_model_parallel_size": 64,
            "expert_tensor_parallel_size": 1,
            "sequence_parallel": False,
            "model_overrides": {
                "gtp_weight_remat_size": gtp,
                "tensor_parallel_num_sequence_shards": q,
            },
        },
        "dynamic_batching": {"enabled": False},
        "sequence_packing": {
            "enabled": True,
            "algorithm": "modified_first_fit_decreasing",
        },
        "make_sequence_length_divisible_by": 128,
    }
    world_size = 64
    if mimo:
        encoder_dp = max(4, expected_dp)
        config["megatron_cfg"]["mimo"] = {
            "parallelism": {
                "module_parallelisms": {
                    "images": dict(
                        tensor_model_parallel_size=1,
                        pipeline_model_parallel_size=1,
                        context_parallel_size=1,
                        data_parallel_size=encoder_dp,
                        rank_offset=0,
                    ),
                    "language": dict(
                        tensor_model_parallel_size=1,
                        pipeline_model_parallel_size=1,
                        context_parallel_size=1,
                        gtp_weight_remat_size=gtp,
                        gtp_remat_num_sequence_shards=q,
                        data_parallel_size=expected_dp,
                        rank_offset=encoder_dp,
                    ),
                }
            }
        }
        del config["megatron_cfg"]["model_overrides"]["gtp_weight_remat_size"]
        world_size += encoder_dp
    cluster = SimpleNamespace(
        world_size=lambda: world_size,
        _sorted_bundle_indices=None,
        num_gpus_per_node=4,
    )
    builder = Mock()
    group = Mock()
    monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", "10.0")
    monkeypatch.setattr(lm_policy, "RayQueue", Mock())
    monkeypatch.setattr(lm_policy, "RayWorkerBuilder", builder)
    monkeypatch.setattr(lm_policy, "RayWorkerGroup", group)
    monkeypatch.setattr(
        lm_policy, "get_hf_config", Mock(return_value=PretrainedConfig())
    )
    monkeypatch.setattr(lm_policy.FLOPTracker, "from_config", Mock(return_value=None))
    policy = lm_policy.Policy(
        cluster,
        config,
        SimpleNamespace(),
        init_reference_model=False,
        allow_mimo_sft=mimo,
    )
    assert (policy.mimo_config is not None) == mimo
    assert policy.data_parallel_size == expected_dp
    if mimo:
        assert policy.sharding_annotations.names == ["worker"]
    else:
        assert policy.sharding_annotations.get_axis_size("context_parallel") == cp
    assert GTP_WEIGHT_REMAT_AXIS not in policy.sharding_annotations.names
    assert policy.sharding_annotations.layout.size == world_size
    assert (
        builder.call_args.kwargs["worker_sharding_annotations"]
        is policy.sharding_annotations
    )
    assert group.call_args.kwargs["sharding_annotations"] is policy.sharding_annotations


@pytest.mark.parametrize(
    "updates",
    [
        dict(tensor_parallel_num_sequence_shards=3),
        dict(tensor_parallel_num_sequence_shards=2, context_parallel_size=3),
        dict(tensor_model_parallel_size=2, tensor_parallel_num_sequence_shards=2),
    ],
)
def test_driver_rejects_invalid_shards(updates):
    module = dict(
        tensor_model_parallel_size=1,
        context_parallel_size=4,
        gtp_weight_remat_size=4,
    )
    module.update(updates)
    with pytest.raises(ValueError):
        gtp_sequence_shards(module)


@pytest.mark.parametrize("gtp", [16, 64])
def test_full_fold_streams_metadata_across_cp_replicas(gtp):
    policy = object.__new__(TQPolicy)
    policy.mimo_config = None
    policy.sharding_annotations = megatron_token_sharding(
        dict(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            context_parallel_size=gtp,
            gtp_weight_remat_size=gtp,
            tensor_parallel_num_sequence_shards=gtp,
        ),
        world_size=64,
    )
    policy.flops_tracker = None
    policy.worker_group = Mock()
    metas = [SimpleNamespace(sequence_lengths=[8])]

    policy._dispatch_train_microbatches(metas, timer=None)

    dispatch = policy.worker_group.run_all_workers_sharded_data
    dispatch.assert_called_once()
    assert dispatch.call_args.args == ("train_microbatch_presharded",)
    assert dispatch.call_args.kwargs["meta"] is metas
    assert dispatch.call_args.kwargs["in_sharded_axes"] == ["data_parallel"]
    assert "context_parallel" in dispatch.call_args.kwargs["replicate_on_axes"]
    policy.worker_group.get_all_worker_results.assert_called_once_with(
        dispatch.return_value
    )


@pytest.mark.parametrize("q", [1, 2])
def test_independent_gtp_lanes_still_require_producer_placed_metadata(q):
    policy = object.__new__(TQPolicy)
    policy.mimo_config = None
    policy.sharding_annotations = megatron_token_sharding(
        dict(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            context_parallel_size=4,
            gtp_weight_remat_size=4,
            tensor_parallel_num_sequence_shards=q,
        ),
        world_size=64,
    )
    policy.worker_group = Mock()

    with pytest.raises(ValueError, match="producer-placed metadata"):
        policy._dispatch_train_microbatches([object()], timer=None)

    policy.worker_group.run_all_workers_sharded_data.assert_not_called()
