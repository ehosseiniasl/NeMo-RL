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

"""Whole HF importer restores transient sequence topology before publication."""

import json
from copy import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

pytestmark = pytest.mark.mcore


@pytest.fixture
def import_runtime_boundaries(monkeypatch):
    """Prevent process-group/GPU side effects; do not replace importer logic."""
    from megatron.core import parallel_state, rerun_state_machine
    from megatron.core.tensor_parallel import random as mcore_random

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    monkeypatch.setattr(parallel_state, "model_parallel_is_initialized", lambda: False)
    destroy = Mock()
    monkeypatch.setattr(rerun_state_machine, "destroy_rerun_state_machine", destroy)
    # The real importer resets these at the end; restore previous process-global
    # state during teardown so this test cannot affect another model test.
    monkeypatch.setattr(
        mcore_random, "_CUDA_RNG_STATE_TRACKER", mcore_random._CUDA_RNG_STATE_TRACKER
    )
    monkeypatch.setattr(
        mcore_random,
        "_CUDA_RNG_STATE_TRACKER_INITIALIZED",
        mcore_random._CUDA_RNG_STATE_TRACKER_INITIALIZED,
    )
    return destroy


@pytest.mark.parametrize(
    "tp,original_cp,original_shards,runtime_cp,runtime_shards,gtp,expected_q",
    [
        (1, 1, None, 16, 16, 16, 16),
        (1, 2, 1, 16, 16, 16, 16),
        (1, 2, 2, 16, 16, 16, 16),
        (2, 1, 2, 4, 4, 4, 2),
        (2, 1, 2, 4, None, 4, 1),
    ],
    ids=[
        "restore-none",
        "preserve-explicit",
        "preserve-original-q2",
        "tp-inclusive",
        "reset-runtime-override",
    ],
)
def test_whole_import_restores_sequence_metadata_before_publishing(
    monkeypatch,
    tmp_path,
    import_runtime_boundaries,
    tp,
    original_cp,
    original_shards,
    runtime_cp,
    runtime_shards,
    gtp,
    expected_q,
):
    from megatron.bridge.models.gpt_provider import GPTModelProvider
    from megatron.core.tensor_parallel import random as mcore_random

    from nemo_rl.models.megatron import community_import

    provider = GPTModelProvider(
        num_layers=2,
        hidden_size=32,
        ffn_hidden_size=64,
        num_attention_heads=4,
        tensor_model_parallel_size=tp,
        expert_tensor_parallel_size=1,
        context_parallel_size=original_cp,
        sequence_parallel=tp > 1,
        tensor_parallel_num_sequence_shards=original_shards,
        tensor_parallel_num_weight_shards=(original_shards or tp),
    )
    hook_calls = []

    def hf_load_hook(chunks):
        hook_calls.append(chunks)
        chunks[0].weights_loaded = True
        return chunks

    provider.register_pre_wrap_hook(hf_load_hook)
    registered_hooks = tuple(provider._pre_wrap_hooks)
    initialized = []
    model_build = []
    saved = []
    post_wrap_hook = Mock(side_effect=lambda chunks: chunks)

    def initialize_model_parallel(seed):
        assert seed == 0
        initialized.append(
            (
                provider.context_parallel_size,
                provider.gtp_remat_num_sequence_shards,
                provider.gtp_weight_remat_size,
            )
        )

    def provide_distributed_model(*, wrap_with_ddp, post_wrap_hook):
        assert not wrap_with_ddp
        assert tuple(provider._pre_wrap_hooks) == registered_hooks
        model_build.append(
            (
                provider.context_parallel_size,
                provider.tensor_parallel_num_sequence_shards,
                provider.tensor_parallel_num_weight_shards,
            )
        )
        chunks = [SimpleNamespace(config=copy(provider))]
        provider.pre_wrap_hook(chunks)
        return post_wrap_hook(chunks)

    def save_megatron_model(chunks, staging_path):
        assert chunks[0].weights_loaded
        config = chunks[0].config
        snapshot = {
            "cp": config.context_parallel_size,
            "public_sequence_shards": config.tensor_parallel_num_sequence_shards,
            "resolved_sequence_shards": config.gtp_remat_num_sequence_shards,
            "public_weight_shards": config.tensor_parallel_num_weight_shards,
            "expert_weight_shards": config.expert_tensor_parallel_num_weight_shards,
            "tp": config.tensor_model_parallel_size,
        }
        saved.append(snapshot)
        staging = Path(staging_path)
        staging.mkdir()
        (staging / "captured-config.json").write_text(json.dumps(snapshot))

    # These are the costly model/process-group/checkpoint I/O boundaries. Actual
    # provider finalization and all importer override/restoration code execute.
    monkeypatch.setattr(
        provider, "initialize_model_parallel", initialize_model_parallel
    )
    monkeypatch.setattr(
        provider, "provide_distributed_model", provide_distributed_model
    )
    bridge = SimpleNamespace(
        to_megatron_provider=Mock(return_value=provider),
        save_megatron_model=Mock(side_effect=save_megatron_model),
    )
    from_hf = Mock(return_value=bridge)
    monkeypatch.setattr(community_import.AutoBridge, "from_hf_pretrained", from_hf)
    megatron_config = {
        "tensor_model_parallel_size": tp,
        "pipeline_model_parallel_size": 1,
        "context_parallel_size": runtime_cp,
        "expert_model_parallel_size": 1,
        "expert_tensor_parallel_size": 1,
        "num_layers_in_first_pipeline_stage": None,
        "num_layers_in_last_pipeline_stage": None,
        "pipeline_dtype": "bf16",
        "sequence_parallel": tp > 1,
        "gradient_accumulation_fusion": False,
        "model_overrides": {
            "gtp_weight_remat_size": gtp,
            "expert_gtp_weight_remat_size": 1,
            "tensor_parallel_num_sequence_shards": runtime_shards,
        },
    }
    output = tmp_path / "published"
    community_import.import_model_from_hf_name(
        "test/super-config",
        str(output),
        megatron_config,
        model_post_wrap_hook=post_wrap_hook,
    )
    from_hf.assert_called_once_with("test/super-config", trust_remote_code=True)
    bridge.to_megatron_provider.assert_called_once_with(load_weights=True)
    assert initialized == [(runtime_cp, expected_q, gtp)]
    assert model_build == [(runtime_cp, runtime_shards, tp * gtp)]
    expected = {
        "cp": original_cp,
        "public_sequence_shards": original_shards,
        "resolved_sequence_shards": (original_shards // tp if original_shards else 1),
        "public_weight_shards": tp * gtp,
        "expert_weight_shards": 1,
        "tp": tp,
    }
    assert saved == [expected]
    # Actual publication/rename executed after save; no truncated source path.
    assert json.loads((output / "captured-config.json").read_text()) == expected
    assert len(hook_calls) == 1
    post_wrap_hook.assert_called_once()
    import_runtime_boundaries.assert_called_once()
    assert mcore_random._CUDA_RNG_STATE_TRACKER is None
    assert not mcore_random._CUDA_RNG_STATE_TRACKER_INITIALIZED
