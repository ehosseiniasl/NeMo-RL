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

"""Regression tests for fp8 ``hf_overrides`` handling in the vLLM worker.

Covers merging fp8 kwargs with user-supplied hf_overrides, and forwarding
``quantization_config`` to an MTP draft model through a callable override.

Merging fp8 kwargs with user-supplied hf_overrides:

The fp8 path returns a nested ``hf_overrides`` (holding ``quantization_config``).
A naive ``vllm_kwargs.update(fp8_kwargs)`` shallow-merges and clobbers any
user-supplied ``hf_overrides``. This exact bug was introduced, fixed (#1413),
silently reverted (#2188), and re-fixed (#2904). These tests pin the merge
behavior so it cannot regress a third time.
"""

import copy
import functools
import pickle
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from transformers import PretrainedConfig

from nemo_rl.models.generation.vllm.vllm_worker import (
    _log_effective_quantization_ignore_patterns,
    _merge_fp8_kwargs,
    _wrap_mtp_quantization_hf_overrides,
)


def test_logs_effective_quantization_ignore_patterns(capsys) -> None:
    vllm_cfg = {
        "quantization_ignore_patterns": ["model.layers.*.self_attn.*"],
    }
    vllm_kwargs = {
        "hf_overrides": {
            "quantization_config": {
                "ignore": ["model.layers.*.self_attn.*", "lm_head"],
            }
        }
    }

    _log_effective_quantization_ignore_patterns(vllm_cfg, vllm_kwargs)

    assert capsys.readouterr().out == (
        "NRL_MXFP8_EFFECTIVE_IGNORE=['model.layers.*.self_attn.*', 'lm_head']\n"
    )


def test_does_not_log_ignore_patterns_when_unconfigured(capsys) -> None:
    _log_effective_quantization_ignore_patterns({}, {})

    assert capsys.readouterr().out == ""


def test_fp8_and_user_hf_overrides_coexist():
    """Both fp8's quantization_config and a user override survive the merge."""
    vllm_kwargs = {"hf_overrides": {"max_position_embeddings": 8192}}
    fp8_kwargs = {
        "quantization": "fp8",
        "kv_cache_dtype": "auto",
        "hf_overrides": {"quantization_config": {"weight_block_size": [128, 128]}},
    }

    _merge_fp8_kwargs(vllm_kwargs, fp8_kwargs)

    # fp8 quantization settings applied
    assert vllm_kwargs["quantization"] == "fp8"
    assert vllm_kwargs["kv_cache_dtype"] == "auto"
    # fp8's quantization_config survives ...
    assert vllm_kwargs["hf_overrides"]["quantization_config"] == {
        "weight_block_size": [128, 128]
    }
    # ... and so does the user-supplied override
    assert vllm_kwargs["hf_overrides"]["max_position_embeddings"] == 8192


def test_user_hf_overrides_take_precedence():
    """On key collision, the user-supplied hf_overrides value wins."""
    vllm_kwargs = {
        "hf_overrides": {
            "quantization_config": {
                "user": "wins",
                "ignore": ["model.layers.0.self_attn.*"],
            }
        }
    }
    fp8_kwargs = {
        "hf_overrides": {
            "quantization_config": {
                "fp8": "base",
                "ignore": ["lm_head"],
                "ignored_layers": ["lm_head"],
            }
        },
    }

    _merge_fp8_kwargs(vllm_kwargs, fp8_kwargs)

    assert vllm_kwargs["hf_overrides"]["quantization_config"] == {
        "fp8": "base",
        "user": "wins",
        "ignore": ["lm_head", "model.layers.0.self_attn.*"],
        "ignored_layers": ["lm_head"],
    }


def test_none_user_quantization_config_keeps_generated_config():
    vllm_kwargs = {"hf_overrides": {"quantization_config": None}}
    fp8_kwargs = {
        "hf_overrides": {
            "quantization_config": {
                "ignore": ["lm_head"],
                "ignored_layers": ["lm_head"],
            }
        }
    }

    _merge_fp8_kwargs(vllm_kwargs, fp8_kwargs)

    assert vllm_kwargs["hf_overrides"]["quantization_config"] == {
        "ignore": ["lm_head"],
        "ignored_layers": ["lm_head"],
    }


def test_non_mapping_user_quantization_config_is_rejected():
    vllm_kwargs = {"hf_overrides": {"quantization_config": "invalid"}}
    fp8_kwargs = {"hf_overrides": {"quantization_config": {"ignore": ["lm_head"]}}}

    with pytest.raises(
        ValueError, match="hf_overrides.quantization_config must be a mapping"
    ):
        _merge_fp8_kwargs(vllm_kwargs, fp8_kwargs)


def test_no_existing_hf_overrides():
    """fp8's hf_overrides apply cleanly when the user supplied none."""
    vllm_kwargs = {}
    fp8_kwargs = {
        "quantization": "fp8",
        "hf_overrides": {"quantization_config": {"weight_block_size": [128, 128]}},
    }

    _merge_fp8_kwargs(vllm_kwargs, fp8_kwargs)

    assert vllm_kwargs["hf_overrides"] == {
        "quantization_config": {"weight_block_size": [128, 128]}
    }


def test_none_hf_overrides_treated_as_empty():
    """A ``None`` hf_overrides (e.g. from config defaults) is handled as empty."""
    vllm_kwargs = {"hf_overrides": None}
    fp8_kwargs = {
        "hf_overrides": {"quantization_config": {"weight_block_size": [128, 128]}},
    }

    _merge_fp8_kwargs(vllm_kwargs, fp8_kwargs)

    assert vllm_kwargs["hf_overrides"] == {
        "quantization_config": {"weight_block_size": [128, 128]}
    }


def test_source_fp8_kwargs_not_mutated():
    """The merge must not mutate the caller's fp8_kwargs dict."""
    vllm_kwargs = {}
    fp8_kwargs = {
        "quantization": "fp8",
        "hf_overrides": {"quantization_config": {"weight_block_size": [128, 128]}},
    }

    _merge_fp8_kwargs(vllm_kwargs, fp8_kwargs)

    assert "hf_overrides" in fp8_kwargs


@pytest.mark.vllm
def test_vllm_keeps_target_dict_overrides_out_of_draft_model():
    from vllm.config.speculative import SpeculativeConfig

    draft_hf_overrides = SpeculativeConfig.compose_draft_hf_overrides(
        {
            "quantization_config": {
                "quant_method": "modelopt",
                "quant_algo": "MXFP8",
                "ignore": ["lm_head"],
            }
        }
    )

    assert draft_hf_overrides is SpeculativeConfig.hf_config_override


@pytest.fixture
def mtp_hf_overrides() -> functools.partial:
    # Load the optional vLLM backend only when these tests run.
    from nemo_rl.models.generation.vllm.quantization.fp8 import (
        apply_mtp_quantization_hf_overrides,
    )

    return functools.partial(
        apply_mtp_quantization_hf_overrides,
        {
            "quantization_config": {
                "quant_method": "modelopt",
                "quant_algo": "MXFP8",
                "ignore": ["mtp.*", "lm_head"],
            },
            "model_type": "nemotron_h",
            "architectures": ["NemotronHForCausalLM"],
            "num_nextn_predict_layers": 7,
            "max_position_embeddings": 8192,
            "text_config": {
                "hidden_size": 128,
                "rope_parameters": {"factor": 2.0},
            },
        },
    )


@pytest.mark.vllm
def test_mtp_callable_preserves_target_override_semantics(
    mtp_hf_overrides: functools.partial,
) -> None:
    target = PretrainedConfig(
        model_type="nemotron_h",
        architectures=["OriginalModel"],
        text_config=PretrainedConfig(
            hidden_size=64,
            num_hidden_layers=2,
            rope_parameters={"rope_type": "linear", "factor": 1.0},
        ),
        quantization_config={"stale": True},
    )
    original_overrides = copy.deepcopy(mtp_hf_overrides.args[0])

    assert mtp_hf_overrides(target) is target
    assert target.architectures == ["NemotronHForCausalLM"]
    assert target.num_nextn_predict_layers == 7
    assert target.max_position_embeddings == 8192
    assert target.text_config.hidden_size == 128
    assert target.text_config.num_hidden_layers == 2
    assert target.text_config.rope_parameters == {"rope_type": "linear", "factor": 2.0}
    assert target.quantization_config == original_overrides["quantization_config"]
    target.quantization_config["ignore"].append("target.only")
    assert mtp_hf_overrides.args[0] == original_overrides


@pytest.mark.vllm
@pytest.mark.parametrize("multimodal", [False, True])
def test_mtp_draft_receives_only_quantization_overrides(
    mtp_hf_overrides: functools.partial, multimodal: bool
) -> None:
    from vllm.config.speculative import SpeculativeConfig

    original = PretrainedConfig(
        model_type="nemotron_h",
        architectures=["NemotronHForCausalLM"],
        num_nextn_predict_layers=1,
        max_position_embeddings=4096,
    )
    if multimodal:
        original = PretrainedConfig(
            model_type="nemotron_h_omni",
            architectures=["NemotronH_Omni_Reasoning_V3"],
            text_config=original,
        )
    expected_draft = SpeculativeConfig.hf_config_override(copy.deepcopy(original))
    expected_draft.quantization_config = copy.deepcopy(
        mtp_hf_overrides.args[0]["quantization_config"]
    )

    # Engine subprocesses must be able to deserialize the composed callable.
    compose = SpeculativeConfig.compose_draft_hf_overrides(mtp_hf_overrides)
    draft = pickle.loads(pickle.dumps(compose))(original)

    assert draft.to_dict() == expected_draft.to_dict()
    assert draft.model_type == "nemotron_h_mtp"
    assert draft.architectures == ["NemotronHMTPModel"]
    assert draft.n_predict == 1
    assert draft.max_position_embeddings == 4096
    draft.quantization_config["ignore"].append("draft.only")
    assert mtp_hf_overrides.args[0]["quantization_config"]["ignore"] == [
        "mtp.*",
        "lm_head",
    ]


@pytest.mark.vllm
def test_mtp_exclusions_survive_quant_config_loading(
    mtp_hf_overrides: functools.partial,
) -> None:
    from vllm.config import LoadConfig
    from vllm.config.speculative import SpeculativeConfig
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
    from vllm.model_executor.model_loader.weight_utils import get_quant_config

    compose = SpeculativeConfig.compose_draft_hf_overrides(mtp_hf_overrides)
    draft = compose(
        PretrainedConfig(
            model_type="nemotron_h",
            architectures=["NemotronHForCausalLM"],
            num_nextn_predict_layers=1,
        )
    )
    # No checkpoint path: loading must use the propagated config, not fall
    # back to searching the BF16 checkpoint for a quantization config file.
    model_config = SimpleNamespace(
        quantization="modelopt_mxfp8",
        quantization_config=None,
        hf_config=draft,
        hf_overrides=compose,
    )
    quant_config = get_quant_config(model_config, LoadConfig())

    assert quant_config.get_name() == "modelopt_mxfp8"
    assert quant_config.is_layer_excluded("mtp.layers.0.mlp.experts")
    assert not quant_config.is_layer_excluded("model.layers.0.mlp.experts")
    assert isinstance(
        quant_config.get_quant_method(Mock(spec=LinearBase), "mtp.layers.0.eh_proj"),
        UnquantizedLinearMethod,
    )


@pytest.mark.parametrize(
    "mtp_enabled, hf_overrides",
    [
        (False, {"quantization_config": {"quant_method": "modelopt"}}),
        (True, None),
        (True, {}),
        (True, {"quantization_config": {}}),
        (True, {"max_position_embeddings": 8192}),
        (True, lambda config: config),
    ],
)
def test_wrap_mtp_hf_overrides_leaves_kwargs_unchanged(
    mtp_enabled: bool, hf_overrides
) -> None:
    vllm_kwargs = {"hf_overrides": hf_overrides}
    expected = copy.copy(vllm_kwargs)

    _wrap_mtp_quantization_hf_overrides(vllm_kwargs, mtp_enabled)

    assert vllm_kwargs == expected
    assert vllm_kwargs["hf_overrides"] is hf_overrides


def test_wrap_mtp_hf_overrides_ignores_missing_hf_overrides() -> None:
    vllm_kwargs: dict = {}

    _wrap_mtp_quantization_hf_overrides(vllm_kwargs, True)

    assert vllm_kwargs == {}


@pytest.mark.vllm
def test_wrap_mtp_hf_overrides_binds_picklable_partial() -> None:
    from nemo_rl.models.generation.vllm.quantization.fp8 import (
        apply_mtp_quantization_hf_overrides,
    )

    overrides = {"quantization_config": {"quant_method": "modelopt", "ignore": ["a"]}}
    vllm_kwargs = {"hf_overrides": overrides}

    _wrap_mtp_quantization_hf_overrides(vllm_kwargs, True)

    wrapped = vllm_kwargs["hf_overrides"]
    assert isinstance(wrapped, functools.partial)
    assert wrapped.func is apply_mtp_quantization_hf_overrides
    assert wrapped.args == (overrides,)
    assert wrapped.args[0] is not overrides
    assert pickle.loads(pickle.dumps(wrapped)).args == wrapped.args
