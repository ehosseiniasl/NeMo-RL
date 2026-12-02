# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
"""Reuse serving capture and row finalization in the synchronous Gym trainer."""

from __future__ import annotations

import asyncio
import copy
import secrets
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch

from nemo_rl.data.captured_media import media_capture_family
from nemo_rl.data_plane.column_io import read_columns
from nemo_rl.data_plane.tq_token_sink import MEDIA_STAGING_FIELDS, STAGING_FIELDS
from nemo_rl.environments.nemo_gym import as_nemo_gym_shard_set
from nemo_rl.environments.nemo_gym_task import (
    get_nemo_gym_attribution_key,
    validate_nemo_gym_harness_result,
)
from nemo_rl.experience.reward_penalties import RewardLogContext, compute_reward_checks
from nemo_rl.experience.rollout_reassembler import RolloutReassembler
from nemo_rl.experience.rollouts import (
    EffortLevelsConfig,
    _bucket_nemo_gym_rows_by_instance,
    _merge_nemo_gym_instance_streams,
    _NemoGymStreamAccumulator,
    _prepare_nemo_gym_rows,
    get_nemo_gym_thinking_tags,
)
from nemo_rl.models.generation.interfaces import GenerationSamplingParams


def sync_capture_settings(config: Any) -> dict[str, Any] | None:
    """Return an explicitly enabled capture block, leaving old sync recipes alone."""
    value = getattr(config, "token_capture", None)
    if value is not None and hasattr(value, "model_dump"):
        value = value.model_dump()
    return dict(value) if value and value.get("enabled", False) else None


def prepare_sync_capture(config: Any) -> dict[str, Any] | None:
    """Validate the existing capture protocol before any sync workers are built."""
    settings = sync_capture_settings(config)
    if settings is None:
        return None
    # Local imports avoid the shared GRPO/SingleController configuration cycle.
    from nemo_rl.algorithms.single_controller_utils.config import TokenCaptureConfig

    generation = config.policy["generation"]
    if (
        not config.data_plane
        or not config.data_plane.get("enabled")
        or not config.env.get("should_use_nemo_gym")
        or config.grpo.async_grpo.enabled
        or generation["backend"] != "vllm"
        or not generation["vllm_cfg"].get("async_engine")
        or not generation["vllm_cfg"].get("expose_http_server")
    ):
        raise ValueError(
            "Synchronous token capture requires the sync TQ Gym trainer and "
            "the vLLM async HTTP engine; GRPO scheduling remains synchronous"
        )
    parsed = TokenCaptureConfig.model_validate(settings)
    if parsed.forest_training or parsed.defer_routed_experts_to_policy:
        raise ValueError(
            "Synchronous token capture currently requires forest_training=false "
            "and defer_routed_experts_to_policy=false"
        )
    if config.grpo.use_dynamic_sampling:
        raise ValueError("Synchronous token capture does not support dynamic sampling")
    if parsed.min_valid_fraction_per_group is not None:
        raise ValueError(
            "Synchronous token capture does not support min_valid_fraction_per_group"
        )
    if config.grpo.length_penalty is not None:
        raise ValueError(
            "Synchronous token capture does not yet support length_penalty"
        )
    if config.grpo.val_at_start or config.grpo.val_at_end or config.grpo.val_period:
        raise ValueError(
            "Synchronous token capture currently requires validation disabled"
        )
    if generation.get("top_logprobs", 0):
        raise ValueError("Synchronous token capture requires generation.top_logprobs=0")
    parsed.generation_backend = "vllm"
    parsed.control_auth_token = parsed.control_auth_token or secrets.token_hex(32)
    parsed.capture_dir = parsed.capture_dir or str(
        Path(config.logger.log_dir).resolve() / "gym_token_capture"
    )
    config.token_capture = parsed.model_dump()
    return config.token_capture


def install_sync_capture(
    config: Any, policy: Any, generation: Any, processor: Any
) -> None:
    """Install the same processed-media sink used by SingleController."""
    settings = sync_capture_settings(config)
    if settings is None:
        return
    from nemo_rl.algorithms.single_controller_utils.setup import (
        _validate_nemotron4_video_capture_config,
    )
    from nemo_rl.models.generation.interfaces import router_replay_enabled

    capture_media = processor is not None
    family = media_capture_family(processor) if capture_media else None
    if capture_media and family not in ("nemotron4", "omni"):
        raise ValueError(f"Unsupported synchronous captured-media family: {family}")
    if family == "nemotron4":
        _validate_nemotron4_video_capture_config(
            config, config.policy, config.policy["generation"]
        )
    fields = list(STAGING_FIELDS)
    if capture_media:
        fields.extend(MEDIA_STAGING_FIELDS)
    if router_replay_enabled(config.policy):
        from nemo_rl.data_plane.schema import ROUTED_EXPERTS_FIELD

        fields.append(ROUTED_EXPERTS_FIELD)
    policy.dp_client.register_partition(
        partition_id=settings["staging_partition"],
        fields=fields,
        num_samples=config.policy["train_global_batch_size"],
        consumer_tasks=["finalize", "prev_lp", "train"],
    )
    media = generation.setup_token_capture(
        config.data_plane,
        settings["staging_partition"],
        capture_media=capture_media,
        media_family=family,
        top_logprobs=0,
        generation_prefix_cuts_enabled=False,
        generation_cut_control_token=settings["control_auth_token"],
        generation_cut_control_timeout_s=settings["control_timeout_s"],
    )
    if capture_media and media is None:
        raise RuntimeError("Serving workers did not provide captured-media geometry")
    generation.set_rollout_weight_version(0)


async def _collect_sync_receipts(
    input_batch: Any, task_to_env: Any, config: Any, group_size: int
) -> list[Any]:
    """Drain the entire step, preserving prompt groups and their input-row order."""
    rows = input_batch["extra_env_info"]
    if group_size <= 0 or len(rows) % group_size:
        raise ValueError("Synchronous capture needs complete prompt groups")
    generation = config.policy["generation"]
    sampling = GenerationSamplingParams.from_generation_config(generation)
    _prepare_nemo_gym_rows(rows, generation, sampling, group_size)
    accumulator = _NemoGymStreamAccumulator(rows=rows, num_generations=group_size)
    buckets = _bucket_nemo_gym_rows_by_instance(
        rows, as_nemo_gym_shard_set(task_to_env["nemo_gym"]), group_size
    )
    groups = {}
    effort = config.env["nemo_gym"].get("effort_levels")
    effort_config = EffortLevelsConfig.model_validate(effort) if effort else None
    async for rowidx, resolved_agent, result, _, _ in _merge_nemo_gym_instance_streams(
        buckets, "timing/rollout", False, config.grpo.debug_payload_metrics
    ):
        if not isinstance(result, dict) or "receipt" not in result:
            raise ValueError("Synchronous capture requires a receipt for every rollout")
        row = rows[rowidx]
        routing = validate_nemo_gym_harness_result(result, row)
        if routing is not None:
            result["harness_routing"] = routing
        if resolved_agent is not None:
            row["agent_ref"] = copy.deepcopy(resolved_agent)
            result["agent_ref"] = copy.deepcopy(resolved_agent)
        else:
            row.pop("agent_ref", None)
            result.pop("agent_ref", None)
        attribution = get_nemo_gym_attribution_key(
            result
        ) or get_nemo_gym_attribution_key(row)
        if attribution is None:
            raise ValueError("Captured sync rollout has no resolved attribution")
        row["attribution_key"] = result["attribution_key"] = attribution
        result["reward_checks"] = compute_reward_checks(
            result["full_result"], row, effort_config
        )
        result["reward_log_context"] = RewardLogContext(
            agent_name=attribution, harness_routing=routing, full_result_json=None
        )
        complete = accumulator.add(rowidx, result, resolved_agent_ref=resolved_agent)
        if complete is not None:
            groups[complete.group_index] = complete
    accumulator.finish()
    return [groups[index] for index in range(len(rows) // group_size)]


def captured_sync_rollout_to_tq(
    *,
    input_batch: Any,
    task_to_env: Any,
    config: Any,
    generation: Any,
    tokenizer: Any,
    dp_client: Any,
    partition_id: str,
    group_size: int,
    finish_generation: bool,
    carry_keys: list[str] | None,
    weight_version: int | None,
) -> tuple[Any, dict[str, Any], dict[str, Any], Any]:
    """Finalize an entire sync step before returning any batch to the trainer."""
    settings = sync_capture_settings(config)
    assert settings is not None
    if type(weight_version) is not int or weight_version < 0:
        raise ValueError(
            "Synchronous capture requires the actual completed optimizer-step version"
        )
    generation.set_rollout_weight_version(weight_version)
    groups = asyncio.run(
        _collect_sync_receipts(input_batch, task_to_env, config, group_size)
    )
    media_columns = generation._token_capture_media
    effort = config.env["nemo_gym"].get("effort_levels")
    finalizer = RolloutReassembler(
        dp_client,
        partition_id=partition_id,
        staging_partition=settings["staging_partition"],
        pad_token_id=tokenizer.pad_token_id,
        max_seq_len=config.policy["max_total_sequence_length"],
        capture_media=media_columns is not None,
        media_columns=media_columns,
        router_replay_enabled=bool(
            (config.policy.get("router_replay") or {}).get("enabled")
        ),
        reward_penalty_config=config.reward_penalties,
        length_penalty_config=config.grpo.length_penalty,
        effort_config=EffortLevelsConfig.model_validate(effort) if effort else None,
        tokenizer=tokenizer,
        thinking_tags=get_nemo_gym_thinking_tags(config.env),
    )
    metas, generation_lengths, attributes, agents = [], [], [], []
    metrics: dict[str, Any] = {}
    for group in groups:
        uid = uuid.uuid4().hex
        results = group.results
        originals = [item["full_result"] for item in results]
        mask = [
            bool(item.get("instance_config", {}).get("mask_sample", False))
            for item in originals
        ]
        if not config.env.get("should_mask_flagged_samples", True):
            mask = [False] * len(mask)
        first = group.group_index * group_size
        multipliers = input_batch.get("loss_multiplier")
        loss_multiplier = float(multipliers[first]) if multipliers is not None else 1.0
        finalized = finalizer.finalize_group(
            uid,
            [item["rollout_id"] for item in results],
            [item["receipt"] for item in results],
            [float(item["reward"]) for item in originals],
            mask_sample=mask,
            fallback_weight_version=weight_version,
            prompt_idx=int(group.rows[0].get("_ng_task_index", group.group_index)),
            loss_multiplier=loss_multiplier,
            canonical_sample_ids=[f"{uid}_g{i}" for i in range(group_size)],
            reward_checks=[item.get("reward_checks") for item in results],
            reward_log_contexts=[item.get("reward_log_context") for item in results],
        )
        if finalized.dropped or finalized.meta is None:
            raise RuntimeError(f"Captured sync group rejected: {finalized.drop_reason}")
        metas.append(finalized.meta)
        generation_lengths.extend(finalized.generation_lengths)
        occurrence_totals = {
            key: metrics.get(key, 0.0) + finalized.metrics.get(key, 0.0)
            for key in ("finalize/image_occurrences", "finalize/video_occurrences")
        }
        metrics.update(finalized.metrics)
        metrics.update(occurrence_totals)
        attributes.extend(get_nemo_gym_attribution_key(row) for row in group.rows)
        agents.extend(row.get("agent_ref") for row in group.rows)
    meta = metas[0].concat(*metas[1:])
    # Scalar/short sequence carry only; captured pixels and token logprobs stay in TQ.
    columns = read_columns(
        dp_client,
        meta,
        ["total_reward", "sample_mask", "mask_sample", "truncated", "input_lengths"],
    )
    length = torch.tensor(meta.sequence_lengths, dtype=torch.long)
    response_lengths = np.empty(len(generation_lengths), dtype=object)
    for i, values in enumerate(generation_lengths):
        response_lengths[i] = list(values)
    metrics["mean_gen_tokens_per_sample"] = float(
        np.mean([sum(values) for values in generation_lengths])
    )
    carry = {
        "total_reward": columns["total_reward"],
        "loss_multiplier": columns["sample_mask"],
        "mask_sample": columns["mask_sample"],
        "truncated": columns["truncated"],
        "length": length,
        "input_lengths": columns["input_lengths"],
        "response_token_lengths": response_lengths,
        "attribution_key": attributes,
        "agent_ref": agents,
    }
    if carry_keys is not None:
        missing = set(carry_keys) - carry.keys()
        if missing:
            raise ValueError(
                f"Captured sync carry fields unavailable: {sorted(missing)}"
            )
        carry = {key: carry[key] for key in carry_keys}
    if finish_generation:
        generation.finish_generation()
    return meta, carry, metrics, generation.get_logger_metrics()
