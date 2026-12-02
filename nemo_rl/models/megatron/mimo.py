# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""NeMo-RL adapters for the Megatron-Bridge MIMO configuration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional, cast

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from nemo_rl.distributed.named_sharding import GTP_WEIGHT_REMAT_AXIS, NamedSharding
from nemo_rl.models.megatron.nm4_video_temporal_compression import (
    VideoTemporalCompressionConfig,
)

if TYPE_CHECKING:
    from megatron.bridge.models.megatron_mimo import (
        MegatronMIMOParallelismConfig,
    )


class MIMOSFTConfig(BaseModel):
    """SFT-v2 adapter around Bridge's native heterogeneous-parallelism config."""

    model_config = ConfigDict(extra="allow")

    # Opaque pass-through to Bridge, which owns the schema and its defaults.
    # Keep plain data here: the driver/controller do not have backend dependencies.
    parallelism: dict[str, Any]
    # True shares the encoder batch via TransferQueue; False uses local role loaders.
    single_owner_loader: bool = True
    # Derive bridge receive shapes from host media metadata. Requires single-owner
    # loading; multiple encoder sources also require own-image decode.
    bridge_shapes_from_batch: bool = False
    # When encoder DP > language DP, the encoder ranks of a lane split each pack's
    # images and video tubelets into contiguous ranges of equal cost. Cost of one
    # unit = its patches per frame + this weight per frame.
    encoder_media_split_frame_weight: int = Field(default=165, ge=0)
    # Frames per video tubelet, the smallest piece that split keeps whole. Used only
    # when the model provider declares no video_temporal_patch_size (Nemotron4
    # providers always do, and GRPO uses the provider's T).
    encoder_media_split_temporal_patch_size: int = Field(default=2, gt=0)
    # Look-ahead balance (own-image decode only): plan the micro-batches of this
    # many updates at once over all LLM replicas. A block ends at each save; a
    # deadline save waits for the end of the block, so leave
    # checkpoint_must_save_by a margin of this many update times.
    lookahead_balance_updates: int = Field(default=1, ge=1)
    # Look-ahead pack cost = tokens + sum(len^2) / lookahead_attention_tokens
    # + lookahead_encoder_tokens / (packs per replica-update) x encoder cost.
    # Document length at which attention FLOPs equal the other FLOPs: active
    # params / (attention layers x query width); NM4: 7.86e9 / (11 x 16 x 256).
    lookahead_attention_tokens: int = Field(default=174_000, gt=0)
    # LLM tokens per encoder cost unit: encoder time per unit / LLM time per
    # token, measured on NM4 (5.3-6.9).
    lookahead_encoder_tokens: float = Field(default=6.0, gt=0)
    # NM4 video tubelet size of the vision encoder and lazy init of its video patch
    # embedder. The only switch that turns T>1 on: without it the model keeps the T of
    # its source checkpoint (T=1 for every checkpoint trained without it). Use this
    # block, not hf_config_overrides, which cannot add undeclared config keys.
    video_temporal_compression: Optional[VideoTemporalCompressionConfig] = None
    # Receive the encoder outputs of a language replica on several of its ranks, not only
    # on its leader (Bridge MegatronMIMOProvider.bridge_spread_fan_in; bitwise the same).
    bridge_spread_fan_in: bool = False


def resolve_mimo_sft_config(policy_config: Mapping[str, Any]) -> MIMOSFTConfig | None:
    """Parse the opt-in MIMO block without importing the training backend."""
    megatron_config = policy_config.get("megatron_cfg") or {}
    raw_config = megatron_config.get("mimo")
    if raw_config is None:
        return None
    return MIMOSFTConfig.model_validate(raw_config)


def _mimo_gtp_sequence_shards(module: Mapping[str, Any]) -> int:
    """Dense GTP ranks that split one sequence (Bridge gtp_remat_num_sequence_shards)."""
    shards = module.get("gtp_remat_num_sequence_shards", 1)
    gtp = module.get("gtp_weight_remat_size") or 1
    if shards not in (1, gtp):
        raise ValueError(
            "MIMO supports gtp_remat_num_sequence_shards of 1 or "
            "gtp_weight_remat_size (full fold) only; partial folds are rejected."
        )
    return shards


def mimo_batch_parallel_size(module: Mapping[str, Any]) -> int:
    """Count independent data lanes: DP x dense GTP / GTP sequence shards.

    Expert GTP changes only the expert weight view, not sample ownership.
    """
    gtp = module.get("gtp_weight_remat_size") or 1
    return module["data_parallel_size"] * gtp // _mimo_gtp_sequence_shards(module)


def mimo_context_parallel_size(module: Mapping[str, Any]) -> int:
    """Runtime CP: external CP x GTP sequence shards."""
    return module["context_parallel_size"] * _mimo_gtp_sequence_shards(module)


def gtp_sequence_shards(module: Mapping[str, Any]) -> int:
    """Resolve sequence partitions inside dense GTP without importing MCore.

    context_parallel_size is the runtime CP degree, as in MCore's Python API.
    The public sequence-shard count includes TP when sequence parallelism is on.
    """
    tp = module["tensor_model_parallel_size"]
    sp = tp if module.get("sequence_parallel", False) else 1
    shards = module.get("tensor_parallel_num_sequence_shards")
    if shards is None:
        return 1
    if (
        isinstance(shards, bool)
        or not isinstance(shards, int)
        or shards < sp
        or shards % sp
    ):
        raise ValueError(
            "tensor_parallel_num_sequence_shards must be positive and divisible by SP."
        )
    q = shards // sp
    if q > 1 and tp > 1 and not module.get("sequence_parallel", False):
        raise ValueError(
            "GTP sequence sharding requires sequence parallelism when TP > 1."
        )
    gtp = module.get("gtp_weight_remat_size") or 1
    if gtp % q or module["context_parallel_size"] % q:
        raise ValueError(
            "GTP sequence shards must divide GTP and runtime context_parallel_size."
        )
    return q


def megatron_token_sharding(
    module: Mapping[str, Any], *, world_size: int
) -> NamedSharding:
    """Describe data and runtime-CP coordinates in MCore's physical rank order."""
    tp = module["tensor_model_parallel_size"]
    cp = module["context_parallel_size"]
    pp = module["pipeline_model_parallel_size"]
    gtp = module.get("gtp_weight_remat_size") or 1
    q = gtp_sequence_shards(module)
    batch_shards = gtp // q
    span = tp * cp * pp * batch_shards
    if world_size <= 0 or world_size % span:
        raise ValueError(
            "world_size must be divisible by TP * runtime CP * PP * GTP batch shards."
        )
    dp = world_size // span
    ranks = np.arange(world_size) + module.get("rank_offset", 0)
    if q == 1:
        ranks = ranks.reshape(pp, dp, batch_shards, cp, tp)
    else:
        ranks = ranks.reshape(pp, dp, cp // q, batch_shards, q, tp)
        ranks = ranks.transpose(0, 1, 3, 2, 4, 5).reshape(pp, dp, batch_shards, cp, tp)
    axes = [
        "pipeline_parallel",
        "data_parallel",
        GTP_WEIGHT_REMAT_AXIS,
        "context_parallel",
        "tensor_parallel",
    ]
    if batch_shards == 1:
        ranks = ranks.squeeze(axis=2)
        axes.remove(GTP_WEIGHT_REMAT_AXIS)
    return NamedSharding(ranks, names=axes)


def mimo_loads_hf_directly(policy_config: Mapping[str, Any]) -> bool:
    """Load HF weights after building MIMO's component groups, without conversion."""
    return (
        policy_config.get("pretrained_checkpoint") is None
        and resolve_mimo_sft_config(policy_config) is not None
    )


def hybridep_group_fits_mimo_replica(megatron_config: Mapping[str, Any]) -> bool:
    """Whether each HybridEP group stays within one MIMO language replica.

    The MIMO grid orders ranks tp-cp-dp-pp and its expert view expt_tp-ep-expt_dp-pp,
    so contiguous expert TP x EP groups stay inside TP x CP replicas when their
    size divides the replica size. Their ranks share one pack, and packing
    alignment (128 x 2 CP, x TP with SP) gives each rank the same 64-aligned token
    count, so MCore's uneven-dispatch padding adds no row.
    The worker checks these first-class sizes against the language module's.
    """
    if megatron_config.get("mimo") is None:
        return False
    expert_group_size = (
        megatron_config["expert_tensor_parallel_size"]
        * megatron_config["expert_model_parallel_size"]
    )
    replica_size = (
        megatron_config["tensor_model_parallel_size"]
        * megatron_config["context_parallel_size"]
    )
    return (
        0 < expert_group_size <= replica_size and replica_size % expert_group_size == 0
    )


def validate_mimo_parallelism(
    mimo_config: MIMOSFTConfig,
    *,
    world_size: int,
    megatron_config: Mapping[str, Any],
) -> "MegatronMIMOParallelismConfig":
    """Worker-only Bridge validation and legacy language-settings check."""
    from megatron.bridge.models.megatron_mimo import (
        MegatronMIMOParallelismConfig,
    )
    from megatron.core.models.mimo.config.role import MIMO_LANGUAGE_MODULE_KEY

    parallelism = TypeAdapter(MegatronMIMOParallelismConfig).validate_python(
        mimo_config.parallelism
    )
    parallelism.finalize(world_size)

    # Existing NeMo-RL setup helpers still read these first-class fields before
    # the standard provider is wrapped by MegatronMIMOProvider. Keep that legacy
    # view consistent with Bridge's authoritative language-module config.
    language = parallelism.get_parallelism(MIMO_LANGUAGE_MODULE_KEY)
    encoders = [
        config
        for name, config in parallelism.module_parallelisms.items()
        if name != MIMO_LANGUAGE_MODULE_KEY
    ]
    if len(encoders) != 1:
        raise ValueError(
            "The initial MIMO SFT v2 data path requires exactly one encoder component."
        )
    if encoders[0].batch_parallel_size < language.batch_parallel_size:
        raise NotImplementedError(
            "MIMO SFT v2 currently requires encoder DP >= language DP; "
            "multi-lane encoder owners are not implemented."
        )
    if encoders[0].batch_parallel_size % language.batch_parallel_size:
        raise ValueError("MIMO encoder DP must be a multiple of language DP.")
    if encoders[0].context_parallel_size != 1:
        raise NotImplementedError("MIMO encoder data delivery currently requires CP=1.")
    for name, config in parallelism.module_parallelisms.items():
        if config.pipeline_model_parallel_size != 1:
            raise NotImplementedError(
                f"MIMO SFT v2 data delivery currently requires {name} PP=1."
            )
    expected_language_parallelism = {
        "tensor_model_parallel_size": megatron_config["tensor_model_parallel_size"],
        "pipeline_model_parallel_size": megatron_config["pipeline_model_parallel_size"],
        # TP x runtime CP x PP; runtime CP includes the GTP sequence shards.
        "dense_model_parallel_size": megatron_config["tensor_model_parallel_size"]
        * megatron_config["context_parallel_size"]
        * megatron_config["pipeline_model_parallel_size"],
        # The controller's lane count must equal Bridge's.
        "batch_parallel_size": mimo_batch_parallel_size(
            mimo_config.parallelism["module_parallelisms"][MIMO_LANGUAGE_MODULE_KEY]
        ),
        "expert_model_parallel_size": megatron_config["expert_model_parallel_size"],
        "expert_tensor_parallel_size": megatron_config["expert_tensor_parallel_size"],
    }
    overrides = megatron_config.get("model_overrides") or {}
    for name in ("gtp_weight_remat_size", "expert_gtp_weight_remat_size"):
        if overrides.get(name) is not None:
            expected_language_parallelism[name] = overrides[name]
    mismatches = {
        name: (getattr(language, name), expected)
        for name, expected in expected_language_parallelism.items()
        if getattr(language, name) != expected
    }
    if mismatches:
        details = ", ".join(
            f"{name}: mimo={actual}, megatron_cfg={expected}"
            for name, (actual, expected) in mismatches.items()
        )
        raise ValueError(
            "MIMO language parallelism must match the existing first-class Megatron settings; "
            + details
        )
    return parallelism


def mimo_rank_to_lane(parallelism: Mapping[str, Any], *, world_size: int) -> list[int]:
    """Map every rank to the language lane whose batch it has to receive.

    ``build_mimo_data_loader_placement`` answers a neighbouring question --
    which rank *owns a loader* for a lane -- and under single-owner loading not
    every rank appears there. GRPO fans data out from the controller, so it
    needs the lane every rank must *see*. Ranks are contiguous ``tp*cp*pp``
    replicas from each module's ``rank_offset``, the same layout that function
    uses; expert parallelism folds into DP and does not widen a replica.
    """
    modules = parallelism["module_parallelisms"]
    language = modules["language"]
    encoders = [config for name, config in modules.items() if name != "language"]
    if len(encoders) != 1:
        raise ValueError("MIMO GRPO requires exactly one encoder component.")
    encoder = encoders[0]

    language_dp = mimo_batch_parallel_size(language)
    encoder_dp = mimo_batch_parallel_size(encoder)
    if language_dp <= 0 or encoder_dp <= 0 or encoder_dp % language_dp:
        raise ValueError(
            f"MIMO encoder DP {encoder_dp} must be a positive multiple of "
            f"language DP {language_dp}."
        )
    stride = encoder_dp // language_dp

    lanes: list[Optional[int]] = [None] * world_size

    def assign(offset: int, replica_size: int, replicas: int, lane_of) -> None:
        for replica in range(replicas):
            start = offset + replica * replica_size
            for rank in range(start, start + replica_size):
                if not 0 <= rank < world_size:
                    raise ValueError(
                        f"MIMO rank {rank} is outside a world of {world_size}."
                    )
                if lanes[rank] is not None:
                    raise ValueError(f"MIMO rank {rank} is claimed by two modules.")
                lanes[rank] = lane_of(replica)

    assign(
        language["rank_offset"],
        _replica_size(language),
        language_dp,
        lambda replica: replica,
    )
    assign(
        encoder["rank_offset"],
        _replica_size(encoder),
        encoder_dp,
        lambda replica: replica // stride,
    )

    unassigned = [rank for rank, lane in enumerate(lanes) if lane is None]
    if unassigned:
        raise ValueError(
            f"MIMO leaves ranks {unassigned} without a module; the parallelism "
            "block does not cover the world."
        )
    return cast(list[int], lanes)


@dataclass(frozen=True)
class MimoRefitLayout:
    """The order every MIMO trainer rank walks one refit stream in.

    No MIMO rank exports the whole model: each hosts one module, while a refit
    broadcast needs every member of its group to walk the same parameter
    sequence. This is that sequence: each module's parameters in its exporter's
    order, modules ordered by the first rank that hosts them.

    Attributes:
        param_info: Metadata of every parameter in the stream, keyed by HF name
            and in stream order.
        module_params: Each module's parameter names, in stream order.
        module_owner: The first rank hosting each module.
    """

    param_info: dict[str, Any]
    module_params: dict[str, list[str]]
    module_owner: dict[str, int]


def merge_mimo_refit_param_info(
    gathered: Sequence[Optional[tuple[str, Mapping[str, Any]]]],
) -> MimoRefitLayout:
    """Merge per-rank ``(module_name, param_info)`` reports into one layout.

    ``gathered`` is indexed by trainer rank. The first report of each module
    wins, so the module rank 0 hosts comes first. ``None`` marks a rank that
    did not report.

    Raises:
        RuntimeError: if two modules export the same parameter, so refit could
            not tell which rank owns it.
    """
    param_info: dict[str, Any] = {}
    module_params: dict[str, list[str]] = {}
    module_owner: dict[str, int] = {}
    for rank, entry in enumerate(gathered):
        if entry is None:
            continue
        module_name, module_param_info = entry
        if module_name in module_owner:
            continue
        module_owner[module_name] = rank
        module_params[module_name] = list(module_param_info)
        collisions = param_info.keys() & module_param_info.keys()
        if collisions:
            raise RuntimeError(
                f"MIMO module {module_name!r} exports parameters another "
                f"module already claimed, so refit cannot tell which rank "
                f"owns them: {sorted(collisions)[:5]}"
            )
        param_info.update(module_param_info)
    return MimoRefitLayout(
        param_info=param_info,
        module_params=module_params,
        module_owner=module_owner,
    )


def _replica_size(module: Mapping[str, Any]) -> int:
    return (
        module["tensor_model_parallel_size"]
        * mimo_context_parallel_size(module)
        * module["pipeline_model_parallel_size"]
    )


def mimo_total_ranks(module: Mapping[str, Any]) -> int:
    """Ranks in a module's span."""
    return _replica_size(module) * mimo_batch_parallel_size(module)


def mimo_worker_sharding(world_size: int) -> NamedSharding:
    """Describe physical Ray workers without inventing a homogeneous MIMO grid."""
    return NamedSharding(np.arange(world_size), names=["worker"])
