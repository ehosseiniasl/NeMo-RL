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

"""Legacy metadata may be inferred only from an unchanged complete row witness."""

from copy import deepcopy
from typing import Any

import pytest

from nemo_rl.algorithms.async_utils.replay_buffer import (
    DataPlaneCheckpointMetadata,
    replay_manifest_digest,
    validate_forest_checkpoint_metadata,
)
from nemo_rl.algorithms.rollout_checkpointing.legacy_forest import (
    normalize_legacy_forest_metadata,
)
from nemo_rl.data_plane import KVBatchMeta
from nemo_rl.models.megatron.mimo import MIMOSFTConfig

LegacyWitness = tuple[DataPlaneCheckpointMetadata, dict[str, Any]]


@pytest.fixture
def witness() -> LegacyWitness:
    policy = {
        "megatron_cfg": {
            "enabled": True,
            "mimo": {
                "parallelism": {
                    "module_parallelisms": {"language": {"data_parallel_size": 2}}
                }
            },
        },
        "sequence_packing": {
            "enabled": True,
            "fuse_loss": True,
            "max_sequences_per_bin": 1,
        },
        "dynamic_batching": {"enabled": False},
        "max_total_sequence_length": 262144,
        "train_micro_batch_size": 1,
        "logprob_batch_size": 1,
    }
    config = {
        "policy": deepcopy(policy),
        "token_capture": {
            "enabled": True,
            "context_compaction": True,
            "max_train_row_tokens": 262144,
        },
        "grpo": {"num_generations_per_prompt": 16},
    }
    tags = [
        {
            "logical_rollout_id": str(i),
            "logical_group_size": 16,
            "is_execution_padding": False,
            "uses_borrowed_input": i == 0,
            "weight_version": 2,
        }
        for i in range(16)
    ]
    # A borrowed invalid owner and ownerless padding are both valid legacy rows.
    tags += [
        {
            "logical_rollout_id": None,
            "logical_group_size": 16,
            "is_execution_padding": True,
            "uses_borrowed_input": True,
            "weight_version": 2,
        }
        for _ in range(2)
    ]
    batch = KVBatchMeta(
        partition_id="partition",
        task_name="prepared-train",
        sample_ids=[str(i) for i in range(18)],
        tags=tags,
    )
    groups = [
        {
            "group_id": "group",
            "start_weight": 2,
            "end_weight": 2,
            "target_step": 3,
            "meta": batch,
        }
    ]
    digest = replay_manifest_digest(groups)
    replay = {
        "schema_version": 1,
        "storage": "tq_checkpoint",
        "partition_id": "partition",
        "groups": groups,
        "manifest_digest": digest,
    }
    metadata = {
        "data_plane_checkpoint_schema_version": 2,
        "rollout_recovery_schema_version": 5,
        "replay_metadata_schema_version": 1,
        "mode": "authoritative",
        "sampler_name": "ready_first",
        "partition_id": "partition",
        "replay_group_count": 1,
        "replay_manifest_digest": digest,
    }
    return metadata, dict(
        saved_config=config,
        current_policy=policy,
        current_is_ppo=False,
        current_generations=16,
        execution_row_multiple=2,
        replay_state=replay,
    )


def normalize(witness: LegacyWitness) -> DataPlaneCheckpointMetadata:
    metadata, kwargs = witness
    return normalize_legacy_forest_metadata(metadata, **kwargs)


def redigest(witness: LegacyWitness) -> None:
    metadata, kwargs = witness
    replay = kwargs["replay_state"]
    digest = replay_manifest_digest(replay["groups"])
    metadata["replay_manifest_digest"] = replay["manifest_digest"] = digest


def test_complete_witness_supplies_only_validation_metadata(
    witness: LegacyWitness,
) -> None:
    before = deepcopy(witness)
    metadata = normalize(witness)
    assert metadata == dict(
        witness[0], forest_training=True, forest_execution_row_multiple=2
    )
    assert witness == before
    validate_forest_checkpoint_metadata(
        metadata, forest_training=True, execution_row_multiple=2
    )
    with pytest.raises(ValueError, match="missing forest_training"):
        validate_forest_checkpoint_metadata(
            witness[0], forest_training=True, execution_row_multiple=2
        )


@pytest.mark.parametrize("changed_layout", [False, True])
def test_native_typed_mimo_preserves_strict_layout_validation(
    witness: LegacyWitness, changed_layout: bool
) -> None:
    current = witness[1]["current_policy"]["megatron_cfg"]
    parallelism = deepcopy(current["mimo"]["parallelism"])
    if changed_layout:
        parallelism["module_parallelisms"]["language"]["data_parallel_size"] = 4
    typed = MIMOSFTConfig(parallelism=parallelism)
    current["mimo"] = typed
    before = deepcopy(witness)
    if changed_layout:
        with pytest.raises(ValueError, match="MiMO module placements changed"):
            normalize(witness)
    else:
        metadata = normalize(witness)
        validate_forest_checkpoint_metadata(
            metadata, forest_training=True, execution_row_multiple=2
        )
    assert witness == before
    assert current["mimo"] is typed


@pytest.mark.parametrize("key", ["forest_training", "forest_execution_row_multiple"])
def test_partial_or_modern_metadata_remains_native_strict(
    witness: LegacyWitness, key: str
) -> None:
    witness[0][key] = True if key == "forest_training" else 2
    with pytest.raises(ValueError, match="versioned forest metadata"):
        normalize(witness)


@pytest.mark.parametrize("change", ["dp", "packing", "generations", "ppo", "bound"])
def test_changed_consumers_are_not_qualified(
    witness: LegacyWitness, change: str
) -> None:
    _, kw = witness
    if change == "dp":
        kw["execution_row_multiple"] = 4
    elif change == "packing":
        kw["current_policy"]["sequence_packing"]["max_sequences_per_bin"] = 2
    elif change == "generations":
        kw["current_generations"] = 8
    elif change == "ppo":
        kw["current_is_ppo"] = True
    elif change == "bound":
        kw["saved_config"]["token_capture"]["max_train_row_tokens"] = 131072
    with pytest.raises(ValueError):
        normalize(witness)


@pytest.mark.parametrize(
    "change",
    [
        "missing_flag",
        "wrong_bool",
        "padding_owner",
        "padding_input",
        "missing_owner",
        "incomplete_group",
        "logical_size",
    ],
)
def test_invalid_rows_cannot_acquire_forest_mode(
    witness: LegacyWitness, change: str
) -> None:
    tags = witness[1]["replay_state"]["groups"][0]["meta"].tags
    if change == "missing_flag":
        del tags[0]["uses_borrowed_input"]
    elif change == "wrong_bool":
        tags[0]["is_execution_padding"] = 0
    elif change == "padding_owner":
        tags[-1]["logical_rollout_id"] = "owner"
    elif change == "padding_input":
        tags[-1]["uses_borrowed_input"] = False
    elif change == "missing_owner":
        tags[0]["logical_rollout_id"] = None
    elif change == "incomplete_group":
        tags[0]["logical_rollout_id"] = "1"
    elif change == "logical_size":
        tags[0]["logical_group_size"] = 8
    redigest(witness)
    with pytest.raises(ValueError):
        normalize(witness)


def test_original_manifest_must_match_before_row_semantics(
    witness: LegacyWitness,
) -> None:
    witness[1]["replay_state"]["groups"][0]["meta"].tags[0]["weight_version"] = 3
    with pytest.raises(ValueError, match="manifest mismatch"):
        normalize(witness)
