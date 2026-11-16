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
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import nemo_rl.utils.venvs as venvs


@pytest.mark.parametrize("force_rebuild", [False, True])
def test_env_builders_cover_every_reserved_bundle(monkeypatch, force_rebuild):
    nodes = [
        {"NodeID": str(i), "Alive": True, "Resources": {"CPU": 1}} for i in range(20)
    ]
    monkeypatch.setattr(venvs, "G_BUILT_VENVS", {})
    monkeypatch.setattr(venvs, "G_VENV_BUILD_LOCKS", {})
    nodes += [
        {"Alive": False, "Resources": {"CPU": 1}},
        {"Alive": True, "Resources": {"CPU": 0}},
    ]
    monkeypatch.setattr(venvs.ray, "nodes", lambda: nodes)
    monkeypatch.setattr(venvs.ray, "get", lambda value: value)
    monkeypatch.setenv("NRL_FORCE_REBUILD_VENVS", str(force_rebuild).lower())
    group = SimpleNamespace(ready=lambda: "ready")
    placement = Mock(return_value=group)
    monkeypatch.setattr(venvs, "placement_group", placement)
    remove = Mock()
    monkeypatch.setattr(venvs.ray.util, "remove_placement_group", remove)
    scheduled = []

    def options(**kwargs):
        def remote(*args):
            scheduled.append((kwargs, args))
            return "/node-local/worker/bin/python"

        return SimpleNamespace(remote=remote)

    monkeypatch.setattr(venvs, "_env_builder", SimpleNamespace(options=options))

    result = venvs.create_local_venv_on_each_node("uv run --group vllm", "worker")

    placement.assert_called_once_with(
        bundles=[{"CPU": 1}] * 20, strategy="STRICT_SPREAD"
    )
    # The previous unpinned tasks could all execute on the same reserved bundle.
    assert [kwargs["placement_group_bundle_index"] for kwargs, _ in scheduled] == list(
        range(20)
    )
    assert all(kwargs["placement_group"] is group for kwargs, _ in scheduled)
    assert [args for _, args in scheduled] == [
        ("uv run --group vllm", "worker", index, force_rebuild) for index in range(20)
    ]
    assert result == "/node-local/worker/bin/python"
    remove.assert_called_once_with(group)
