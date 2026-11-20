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

"""Validate the old packed MiMO forest format without modifying its checkpoint."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from nemo_rl.algorithms.async_utils.replay_buffer import (
    DataPlaneCheckpointMetadata,
    replay_manifest_digest,
)
from nemo_rl.models.megatron.mimo import MIMOSFTConfig


def normalize_legacy_forest_metadata(
    metadata: DataPlaneCheckpointMetadata,
    *,
    saved_config: Mapping[str, Any],
    current_policy: Mapping[str, Any],
    current_is_ppo: bool,
    current_generations: int,
    execution_row_multiple: int,
    replay_state: dict[str, Any],
) -> DataPlaneCheckpointMetadata:
    """Prove legacy schema-5 packed MiMO rows before supplying omitted mode fields.

    This returns a validation-only metadata copy. Replay rows, tensors, receipts,
    source files, counters and their original manifest digest remain unchanged.
    Unsupported legacy shapes fail rather than guessing an interpretation.
    """

    def require(condition: bool, message: str) -> None:
        if not condition:
            raise ValueError("Legacy forest checkpoint: " + message)

    require(
        not ({"forest_training", "forest_execution_row_multiple"} & metadata.keys()),
        "partially or already versioned forest metadata",
    )
    for name, expected in (
        ("data_plane_checkpoint_schema_version", 2),
        ("rollout_recovery_schema_version", 5),
        ("replay_metadata_schema_version", 1),
    ):
        require(
            type(metadata.get(name)) is int and metadata[name] == expected,
            "unsupported metadata schema",
        )
    require(
        metadata.get("mode") == "authoritative"
        and metadata.get("sampler_name") == "ready_first",
        "unsupported recovery mode",
    )
    capture = saved_config.get("token_capture", {})
    require(
        capture.get("enabled") is True
        and capture.get("context_compaction") is True
        and "forest_training" not in capture,
        "saved config does not identify the legacy forest writer",
    )
    require(
        capture.get("selection_policy") in (None, "returned_history"),
        "unsupported saved call selection",
    )
    require(
        saved_config.get("ppo") is None and not current_is_ppo,
        "value-model consumers need separate qualification",
    )
    saved = saved_config["policy"]
    require(
        saved["megatron_cfg"]["enabled"] is True
        and current_policy["megatron_cfg"]["enabled"] is True,
        "Megatron consumers required",
    )
    for key in (
        "sequence_packing",
        "dynamic_batching",
        "max_total_sequence_length",
        "train_micro_batch_size",
        "logprob_batch_size",
    ):
        require(
            saved[key] == current_policy[key],
            "row consumer configuration changed: " + key,
        )
    packing = saved["sequence_packing"]
    require(
        packing.get("enabled") is True
        and packing.get("fuse_loss") is True
        and packing.get("max_sequences_per_bin") == 1,
        "only fused single-sequence packed rows are qualified",
    )
    require(
        saved["dynamic_batching"].get("enabled") is False,
        "dynamic batching is unsupported",
    )
    for key in ("train_micro_batch_size", "logprob_batch_size"):
        require(
            type(saved[key]) is int and saved[key] == 1,
            "legacy microbatch geometry is not qualified",
        )
    require(
        type(capture.get("max_train_row_tokens")) is int
        and capture["max_train_row_tokens"] == saved["max_total_sequence_length"],
        "legacy physical token bound changed",
    )
    old_megatron, new_megatron = saved["megatron_cfg"], current_policy["megatron_cfg"]
    for key in (
        "tensor_model_parallel_size",
        "pipeline_model_parallel_size",
        "context_parallel_size",
        "virtual_pipeline_model_parallel_size",
    ):
        require(
            old_megatron.get(key) == new_megatron.get(key),
            "model parallel geometry changed: " + key,
        )
    require(
        old_megatron.get("virtual_pipeline_model_parallel_size") is None,
        "interleaved pipeline is unsupported",
    )
    old_mimo, new_mimo = old_megatron.get("mimo"), new_megatron.get("mimo")
    if isinstance(new_mimo, MIMOSFTConfig):
        new_mimo = new_mimo.model_dump(mode="python")
    require(
        isinstance(old_mimo, Mapping) and isinstance(new_mimo, Mapping),
        "saved and current MiMO layouts required",
    )
    require(
        old_mimo["parallelism"] == new_mimo["parallelism"],
        "MiMO module placements changed",
    )
    # The old writer's MBS=LPBS=1 rule and the new packed rule both equal language DP.
    language_dp = old_mimo["parallelism"]["module_parallelisms"]["language"][
        "data_parallel_size"
    ]
    require(
        type(language_dp) is int
        and language_dp > 0
        and type(execution_row_multiple) is int
        and execution_row_multiple == language_dp,
        "actual consumer does not match saved language DP",
    )
    saved_generations = saved_config["grpo"]["num_generations_per_prompt"]
    require(
        type(saved_generations) is int
        and saved_generations > 0
        and type(current_generations) is int
        and current_generations == saved_generations,
        "logical group size changed",
    )
    require(
        type(replay_state.get("schema_version")) is int
        and replay_state["schema_version"] == 1
        and replay_state.get("storage") == "tq_checkpoint",
        "native replay index required",
    )
    groups = replay_state["groups"]
    require(
        isinstance(groups, list)
        and bool(groups)
        and len(groups) == metadata.get("replay_group_count"),
        "complete nonempty replay witness required",
    )
    require(
        replay_state.get("partition_id") == metadata.get("partition_id"),
        "replay partition mismatch",
    )
    digest = replay_manifest_digest(groups)
    require(
        digest
        == replay_state.get("manifest_digest")
        == metadata.get("replay_manifest_digest"),
        "original replay manifest mismatch",
    )
    for group in groups:
        meta = group["meta"]
        tags = meta.tags
        require(
            type(meta.size) is int
            and meta.size > 0
            and meta.size % language_dp == 0
            and len(meta.sample_ids) == meta.size,
            "physical row divisibility mismatch",
        )
        require(
            isinstance(tags, list) and len(tags) == meta.size,
            "per-row custody tags required",
        )
        owners: set[str] = set()
        for tag in tags:
            require(isinstance(tag, dict), "row tags must be dictionaries")
            require(
                type(tag.get("is_execution_padding")) is bool
                and type(tag.get("uses_borrowed_input")) is bool
                and type(tag.get("weight_version")) is int,
                "legacy row semantic flags are missing or invalid",
            )
            require(
                tag.get("logical_group_size") == saved_generations,
                "row logical group size mismatch",
            )
            owner = tag.get("logical_rollout_id")
            if tag["is_execution_padding"]:
                require(
                    owner is None and tag["uses_borrowed_input"] is True,
                    "invalid padding custody",
                )
            else:
                require(isinstance(owner, str) and bool(owner), "logical owner missing")
                owners.add(owner)
        require(len(owners) == saved_generations, "incomplete logical group witness")
    result = cast(DataPlaneCheckpointMetadata, dict(metadata))
    result.update(forest_training=True, forest_execution_row_multiple=language_dp)
    return result


def legacy_forest_metadata_from_checkpoint(
    metadata: DataPlaneCheckpointMetadata,
    *,
    checkpoint_path: str,
    current_policy: Mapping[str, Any],
    current_is_ppo: bool,
    current_generations: int,
    execution_row_multiple: int,
) -> DataPlaneCheckpointMetadata:
    """Read only the small same-run config and replay metadata, never tensor storage."""
    import torch
    import yaml

    root = Path(checkpoint_path)
    # Same trusted metadata-only KVBatchMeta format consumed by the native restorer.
    replay_state = torch.load(
        root / "replay_buffer_metadata.pt", map_location="cpu", weights_only=False
    )
    saved_config = cast(
        Mapping[str, Any], yaml.safe_load((root / "config.yaml").read_text())
    )
    return normalize_legacy_forest_metadata(
        metadata,
        saved_config=saved_config,
        current_policy=current_policy,
        current_is_ppo=current_is_ppo,
        current_generations=current_generations,
        execution_row_multiple=execution_row_multiple,
        replay_state=replay_state,
    )
