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

"""Checkpoint identity contracts when enabling or disabling Gigatoken."""

from copy import deepcopy

import pytest

from nemo_rl.data.energon.config import (
    EnergonLoaderConfig,
    EnergonSourceConfig,
    EnergonTaskEncoderConfig,
)
from nemo_rl.data.energon.sft_dataloader import EnergonSFTDataLoader, _loader_identity


class _FakeLoader:
    def save_state_rank(self) -> dict[str, int]:
        return {"next": 1}

    def restore_state_rank(self, state: dict[str, int]) -> None:
        self.restored = state


def _identity(*, loader_config: EnergonLoaderConfig) -> dict:
    return _loader_identity(
        source=EnergonSourceConfig(path="/data/prepared", split="train"),
        loader_config=loader_config,
        adapter_fingerprint="same-processor",
        split_role="train",
        batch_size=2,
        shuffle=True,
        topology={"logical_rank": 0, "logical_world_size": 1},
        packing_algorithm="greedy_knapsack",
        max_sequences_per_bin=2,
        only_unmask_final=False,
    )


@pytest.mark.parametrize(
    "saved_options",
    [
        {},
        dict(tokenizer_backend="installed"),
        dict(tokenizer_backend="gigatoken"),
    ],
)
@pytest.mark.parametrize("backend", ["installed", "gigatoken"])
def test_resume_allows_tokenizer_engine_changes(
    saved_options: dict, backend: str
) -> None:
    saved = _identity(
        loader_config=EnergonLoaderConfig(
            model_family="nemotron",
            task_encoder=EnergonTaskEncoderConfig(
                name="nemotron4_multimodal", options=saved_options
            ),
        )
    )
    current = _identity(
        loader_config=EnergonLoaderConfig(
            model_family="nemotron",
            task_encoder=EnergonTaskEncoderConfig(
                name="nemotron4_multimodal", options=dict(tokenizer_backend=backend)
            ),
        )
    )
    state = EnergonSFTDataLoader(_FakeLoader(), identity=saved).state_dict()
    original_state = deepcopy(state["identity"])
    raw = _FakeLoader()
    EnergonSFTDataLoader(raw, identity=current).load_state_dict(state)
    assert raw.restored == {"next": 1}
    assert state["identity"] == original_state
    assert "tokenizer_backend" not in current["loader"]["task_encoder"]["options"]
    state["fingerprint"] = "invalid"
    with pytest.raises(ValueError, match="identity changed"):
        EnergonSFTDataLoader(_FakeLoader(), identity=current).load_state_dict(state)


@pytest.mark.parametrize("changed", ["processor", "packing", "dataset", "topology"])
def test_tokenizer_selection_preserves_semantic_identity(changed: str) -> None:
    config = EnergonLoaderConfig(
        model_family="nemotron",
        task_encoder=EnergonTaskEncoderConfig(
            name="nemotron4_multimodal",
            options=dict(tokenizer_backend="gigatoken"),
        ),
    )
    saved = _identity(loader_config=config)
    state = EnergonSFTDataLoader(_FakeLoader(), identity=saved).state_dict()
    current = _identity(loader_config=config)
    if changed == "processor":
        current["adapter"] = "changed-tokenizer-assets"
    elif changed == "packing":
        current["max_sequences_per_bin"] = 3
    elif changed == "dataset":
        current["source"]["path"] = "/data/different"
    else:
        current["topology"]["logical_world_size"] = 2
    with pytest.raises(ValueError, match="identity changed"):
        EnergonSFTDataLoader(_FakeLoader(), identity=current).load_state_dict(state)
