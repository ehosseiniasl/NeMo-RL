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

import sys
from types import ModuleType, SimpleNamespace

import pytest

from examples.converters import convert_hf_to_mimo_bridge as converter


@pytest.fixture
def calls(monkeypatch):
    """Stub out the distributed and Megatron pieces the converter touches."""
    calls: list[str] = []

    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(
        sys,
        "argv",
        ["convert", "--config", "recipe.yaml", "--output-path", "/tmp/ckpt"],
    )
    monkeypatch.setattr(
        converter,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(set_device=lambda device: None)),
    )
    monkeypatch.setattr(
        converter,
        "dist",
        SimpleNamespace(
            init_process_group=lambda backend: calls.append("init"),
            get_world_size=lambda: 1,
            get_rank=lambda: 0,
            barrier=lambda: calls.append("barrier"),
            destroy_process_group=lambda: calls.append("destroy"),
        ),
    )
    monkeypatch.setattr(converter, "register_omegaconf_resolvers", lambda: None)
    monkeypatch.setattr(
        converter,
        "load_config",
        lambda path: {"policy": {"model_name": "nm4", "megatron_cfg": {}}},
    )
    monkeypatch.setattr(
        converter,
        "OmegaConf",
        SimpleNamespace(to_container=lambda config, resolve: config),
    )
    monkeypatch.setattr(converter, "resolve_mimo_sft_config", lambda cfg: object())
    monkeypatch.setattr(
        converter, "validate_mimo_parallelism", lambda *args, **kwargs: object()
    )
    monkeypatch.setattr(
        converter,
        "register_nemotron4_config",
        lambda: calls.append("register_nemotron4_config"),
    )

    def from_hf_pretrained(path, trust_remote_code):
        calls.append("from_hf_pretrained")
        raise RuntimeError("bridge failed")

    bridge_module = ModuleType("megatron.bridge")
    bridge_module.AutoBridge = SimpleNamespace(from_hf_pretrained=from_hf_pretrained)
    conversion_module = ModuleType("megatron.bridge.models.megatron_mimo.conversion")
    conversion_module.MegatronMIMOBridge = object
    monkeypatch.setitem(sys.modules, "megatron.bridge", bridge_module)
    monkeypatch.setitem(
        sys.modules,
        "megatron.bridge.models.megatron_mimo.conversion",
        conversion_module,
    )
    return calls


def test_converter_registers_nm4_config_before_loading(calls):
    with pytest.raises(RuntimeError, match="bridge failed"):
        converter.main()

    assert calls == ["init", "register_nemotron4_config", "from_hf_pretrained"]
