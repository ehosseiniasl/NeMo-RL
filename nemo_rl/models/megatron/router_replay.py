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

from __future__ import annotations

import inspect
import os
from collections.abc import Iterable
from functools import wraps
from typing import Any, Optional

import torch

from nemo_rl.experience.route_assembly import RouteLayout
from nemo_rl.models.generation.interfaces import (
    ROUTED_EXPERTS_MISSING_ROUTE_SENTINEL,
)
from nemo_rl.models.policy import PolicyConfig
from nemo_rl.utils.r3_trace import (
    trace_router_replay_action,
    trace_router_replay_assignment,
)

_ROUTER_REPLAY_VALIDATE_ENV = "NRL_ROUTER_REPLAY_VALIDATE"
_ROUTER_REPLAY_EXCLUDE_MTP_ENV = "NRL_ROUTER_REPLAY_EXCLUDE_MTP"
_ROUTER_REPLAY_AGREEMENT_ENV = "NRL_R3_AGREEMENT"
_MISSING_ROUTE_SENTINEL = ROUTED_EXPERTS_MISSING_ROUTE_SENTINEL
_MISSING_ROUTE_FALLBACK_PATCH_ATTR = "_nrl_missing_route_fallback_patch"
# Per router: which replayed rows are generated tokens, and the running
# agreement sums [prompt, generated] x [matched experts, replayed experts].
_AGREEMENT_ROWS_ATTR = "_nrl_agreement_generated_rows"
_AGREEMENT_SUMS_ATTR = "_nrl_agreement_sums"


def router_replay_enabled(config: PolicyConfig) -> bool:
    return bool((config.get("router_replay") or {}).get("enabled", False))


def configure_vllm_for_router_replay(config: PolicyConfig) -> None:
    """Apply vLLM settings required for Megatron router replay correctness."""
    if not router_replay_enabled(config):
        return

    generation = config.setdefault("generation", {})
    vllm_kwargs = generation.setdefault("vllm_kwargs", {})
    vllm_kwargs["enable_return_routed_experts"] = True


def validate_router_replay_config(config: PolicyConfig) -> None:
    if not router_replay_enabled(config):
        return

    generation = config.get("generation") or {}
    megatron_cfg = config.get("megatron_cfg") or {}

    if generation.get("backend") not in ("vllm", "megatron"):
        raise ValueError("router_replay.enabled requires vLLM or Megatron generation.")
    if not megatron_cfg.get("enabled", False):
        raise ValueError("router_replay.enabled requires the Megatron policy backend.")

    vpp_size = megatron_cfg.get("virtual_pipeline_model_parallel_size")
    if vpp_size not in (None, 1):
        raise ValueError(
            "router_replay.enabled does not support virtual pipeline parallelism yet."
        )
    if megatron_cfg.get("moe_router_fusion"):
        raise ValueError(
            "router_replay.enabled requires policy.megatron_cfg.moe_router_fusion=false: "
            "the fused top-k routing kernel never calls Megatron's router replay hook, "
            "so the replayed experts would be ignored."
        )
    if generation.get("backend") == "megatron":
        _validate_megatron_generation_router_replay_config(config)
    _install_missing_route_fallback_patch()


def _validate_megatron_generation_router_replay_config(config: PolicyConfig) -> None:
    """Reject MInf layouts that cannot record whole-model routes.

    Kept inside the ``backend == "megatron"`` branch: ``merged_inference_megatron_cfg``
    raises on unrelated ``inference_optimized`` combinations that vLLM configs
    never see.
    """
    # Deferred: nemo_rl.models.generation.megatron.config imports this module's
    # package siblings; importing lazily keeps the pair cycle-free.
    from nemo_rl.models.generation.megatron.config import (
        merged_inference_megatron_cfg,
    )

    # MInf records routes into RouterReplay.global_router_replay_instances, which
    # is rank-local, and only ever all-gathers them across TP. With inference
    # PP > 1 the payload's layer axis covers one pipeline stage, and the
    # RouteLayout column check rejects it a full rollout later. Inference
    # PP defaults to training PP, so this is not opt-in.
    inference_pp = merged_inference_megatron_cfg(config).get(
        "pipeline_model_parallel_size", 1
    )
    if inference_pp != 1:
        raise ValueError(
            "router_replay.enabled with Megatron generation requires "
            "pipeline_model_parallel_size=1 on the generation model (got "
            f"{inference_pp}); MInf routing indices are recorded per pipeline "
            "stage and are never gathered across PP. Set policy.generation."
            "mcore_generation_config.pipeline_model_parallel_size=1."
        )


def _iter_model_modules_with_mtp_ancestry(
    model: Any, *, beneath_mtp: bool = False
) -> Iterable[tuple[Any, bool]]:
    """Yield modules and whether MCore identifies them as part of an MTP layer."""
    if isinstance(model, (list, tuple)):
        for item in model:
            yield from _iter_model_modules_with_mtp_ancestry(
                item, beneath_mtp=beneath_mtp
            )
        return

    beneath_mtp = beneath_mtp or bool(getattr(model, "is_mtp_layer", False))
    yield model, beneath_mtp

    children = getattr(model, "children", None)
    if callable(children):
        for child in children():
            yield from _iter_model_modules_with_mtp_ancestry(
                child, beneath_mtp=beneath_mtp
            )


def _router_replay_exclude_mtp_enabled() -> bool:
    value = os.getenv(_ROUTER_REPLAY_EXCLUDE_MTP_ENV, "1").strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(
        f"Invalid {_ROUTER_REPLAY_EXCLUDE_MTP_ENV}={value!r}; expected one of "
        "{'1','true','yes','on','0','false','no','off'}."
    )


def _unwrap_model_config(model: Any) -> Optional[Any]:
    if isinstance(model, (list, tuple)):
        for item in model:
            cfg = _unwrap_model_config(item)
            if cfg is not None:
                return cfg
        return None

    current = model
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        cfg = getattr(current, "config", None)
        if cfg is not None:
            return cfg
        current = getattr(current, "module", None)
    return None


def _hybrid_layer_pattern(model_config: Any) -> Optional[str]:
    """The main-decoder hybrid layer pattern, or None for a plain transformer.

    Megatron-Bridge's ``HybridModelProvider`` carries ``hybrid_layer_pattern``
    (``hybrid_override_pattern`` is the deprecated alias it normalizes from).
    The MTP depths after ``/`` and the pipeline separators ``|`` are not layers.
    """
    for name in ("hybrid_layer_pattern", "hybrid_override_pattern"):
        pattern = getattr(model_config, name, None)
        if pattern:
            # Deferred: plain transformers do not need Megatron's hybrid parser.
            from megatron.core.models.hybrid.hybrid_layer_allocation import (
                Symbols,
                parse_hybrid_pattern,
            )

            main = parse_hybrid_pattern(str(pattern)).main_pattern
            if not main:
                raise ValueError(
                    "router replay requires a nonempty main hybrid pattern"
                )
            return main.replace(Symbols.PIPE, "")
    return None


def _global_moe_layer_numbers(model_config: Any) -> list[int]:
    num_layers = int(getattr(model_config, "num_layers"))

    # Hybrid (Mamba/attention/MoE) stacks place MoE layers by pattern symbol,
    # not by moe_layer_freq: HybridBlock numbers every layer 1..len(pattern)
    # and builds an MoE layer only at 'E'. MInf records one route column per
    # RouterReplay instance, so the expected layer list must follow the same
    # placement or the [T, L, K] payload is rejected as a layout mismatch.
    hybrid_pattern = _hybrid_layer_pattern(model_config)
    if hybrid_pattern is not None:
        # Deferred: only hybrid Megatron models need the upstream symbol table.
        from megatron.core.models.hybrid.hybrid_layer_allocation import Symbols

        if len(hybrid_pattern) != num_layers:
            raise ValueError(
                f"hybrid layer pattern has {len(hybrid_pattern)} layers but "
                f"num_layers={num_layers}"
            )
        return [
            layer_idx + 1
            for layer_idx, symbol in enumerate(hybrid_pattern)
            if symbol == Symbols.MOE
        ]

    moe_layer_freq = getattr(model_config, "moe_layer_freq", 1)

    if isinstance(moe_layer_freq, int):
        if moe_layer_freq <= 0:
            raise ValueError(f"moe_layer_freq must be positive, got {moe_layer_freq}")
        pattern = [1 if i % moe_layer_freq == 0 else 0 for i in range(num_layers)]
    elif isinstance(moe_layer_freq, list):
        if len(moe_layer_freq) != num_layers:
            raise ValueError(
                f"moe_layer_freq has {len(moe_layer_freq)} entries but num_layers={num_layers}"
            )
        pattern = moe_layer_freq
    else:
        raise ValueError(f"Unsupported moe_layer_freq: {moe_layer_freq!r}")

    return [layer_idx + 1 for layer_idx, is_moe in enumerate(pattern) if is_moe]


def _grouped_hybrid_moe_columns(pattern: str) -> tuple[tuple[int, ...], int]:
    """HF decoder-layer column of each MoE layer in a Nemotron4 hybrid stack.

    Nemotron4 packs a mixer and the MoE that follows it into one HF decoder
    layer, so ``ME`` and ``*E`` are one layer each; a mixer not followed by an
    ``E`` (``M``, ``*``, ``-``) is a layer of its own. Their vLLM model captures
    routes per HF decoder layer, which is what older vLLM workers staged; the
    worker now stages the MoE columns only. Any other block (an ``E`` that does not follow
    ``M`` or ``*``) is not a layout this mapping knows, so it raises rather than
    guessing a column. Returns ``(column per MoE layer, num_hf_layers)``.
    """
    columns: list[int] = []
    block = 0
    physical = 0
    while physical < len(pattern):
        if pattern[physical] in "M*" and pattern[physical + 1 : physical + 2] == "E":
            columns.append(block)
            physical += 2
        elif pattern[physical] in "M*-":
            physical += 1
        else:
            raise ValueError(
                f"Unsupported Nemotron4 hybrid block {pattern[physical]!r} at layer "
                f"{physical + 1} of {pattern!r} in router replay"
            )
        block += 1
    return tuple(columns), block


def _is_nemotron4_provider(model_config: Any) -> bool:
    """Whether ``model_config`` is a Nemotron4 provider, the only grouped hybrid."""
    # Deferred: megatron-bridge is only importable in the Megatron environment.
    from megatron.bridge.models.nemotron4.nemotron4_provider import (
        Nemotron4ModelProvider,
    )

    return isinstance(model_config, Nemotron4ModelProvider)


def router_replay_dimensions(model_config: Any) -> tuple[int, int]:
    """Return model-owned ``(num_moe_layers, top_k)`` route dimensions."""
    num_moe_layers = len(_global_moe_layer_numbers(model_config))
    top_k = int(getattr(model_config, "moe_router_topk"))
    if num_moe_layers <= 0 or top_k <= 0:
        raise ValueError(
            "router replay requires positive route dimensions, got "
            f"num_moe_layers={num_moe_layers}, top_k={top_k}"
        )
    return num_moe_layers, top_k


def router_replay_layout(model_config: Any) -> RouteLayout:
    """Return the model-owned route layout: MoE layer numbers, total layers, top-k.

    This is what the deferred route executor needs to accept a fragment with
    one column per transformer layer (older vLLM workers) next to a fragment
    with one column per MoE layer (MInf, and vLLM now); :func:`router_replay_dimensions` is its
    ``(num_moe_layers, top_k)`` projection.
    """
    num_moe_layers, top_k = router_replay_dimensions(model_config)
    extra_payload_columns = {}
    hybrid_pattern = _hybrid_layer_pattern(model_config)
    if hybrid_pattern is not None and _is_nemotron4_provider(model_config):
        columns, num_hf_layers = _grouped_hybrid_moe_columns(hybrid_pattern)
        extra_payload_columns[num_hf_layers] = columns
    return RouteLayout(
        moe_layer_numbers=tuple(_global_moe_layer_numbers(model_config)),
        total_num_layers=int(getattr(model_config, "num_layers")),
        top_k=top_k,
        extra_payload_columns=extra_payload_columns,
    )


def router_replay_dimensions_for_model(model: Any) -> tuple[int, int]:
    """``router_replay_dimensions`` for a possibly wrapped (DDP/Float16) model."""
    model_config = _unwrap_model_config(model)
    if model_config is None:
        raise ValueError(
            "router replay could not resolve the model's TransformerConfig"
        )
    return router_replay_dimensions(model_config)


def _router_replay_instances_for_model(model: Any) -> list[tuple[Any, int]]:
    instances: list[tuple[Any, int]] = []
    seen: set[int] = set()
    exclude_mtp = _router_replay_exclude_mtp_enabled()
    for module, beneath_mtp in _iter_model_modules_with_mtp_ancestry(model):
        if exclude_mtp and beneath_mtp:
            continue
        replay = getattr(module, "router_replay", None)
        layer_number = getattr(module, "layer_number", None)
        if replay is None or layer_number is None:
            continue
        if id(replay) in seen:
            continue
        seen.add(id(replay))
        instances.append((replay, int(layer_number)))
    return instances


def validate_router_replay_instances(model: Any) -> int:
    """Require one replayed router per local MoE layer; return their count.

    A router outside the main-decoder MoE pattern (for example an MTP router
    that ``NRL_ROUTER_REPLAY_EXCLUDE_MTP`` failed to skip) or a MoE layer
    without a ``RouterReplay`` would replay the wrong route column or none.
    """
    model_config = _unwrap_model_config(model)
    if model_config is None:
        raise ValueError("Could not locate Megatron model config for router replay.")
    global_moe_layers = set(_global_moe_layer_numbers(model_config))
    replayed = sorted(
        layer_number for _, layer_number in _router_replay_instances_for_model(model)
    )
    local_moe_layers = sorted(
        _local_layer_numbers_for_model(model).intersection(global_moe_layers)
    )
    if replayed != local_moe_layers:
        raise RuntimeError(
            "router replay needs exactly one RouterReplay per local MoE layer: "
            f"MoE layers {local_moe_layers}, replayed routers {replayed}."
        )
    return len(replayed)


def _local_layer_numbers_for_model(model: Any) -> set[int]:
    layer_numbers: set[int] = set()
    exclude_mtp = _router_replay_exclude_mtp_enabled()
    for module, beneath_mtp in _iter_model_modules_with_mtp_ancestry(model):
        if exclude_mtp and beneath_mtp:
            continue
        layer_number = getattr(module, "layer_number", None)
        if layer_number is None:
            continue
        layer_numbers.add(int(layer_number))
    return layer_numbers


def _normalize_routed_experts_for_mcore(routed_experts: torch.Tensor) -> torch.Tensor:
    if routed_experts.dim() == 4:
        if routed_experts.shape[0] == 1:
            return routed_experts.squeeze(0)
        return routed_experts.transpose(0, 1).reshape(
            routed_experts.shape[0] * routed_experts.shape[1],
            routed_experts.shape[2],
            routed_experts.shape[3],
        )
    if routed_experts.dim() == 3:
        return routed_experts
    raise ValueError(
        "routed_experts must have shape [1, T, L, K], [B, S, L, K], or [T, L, K]; "
        f"got {tuple(routed_experts.shape)}"
    )


def _router_replay_validation_enabled() -> bool:
    return os.getenv(_ROUTER_REPLAY_VALIDATE_ENV, "0").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def router_replay_agreement_enabled() -> bool:
    """Whether to measure how often the router's own top-k matches the replayed one."""
    return os.getenv(_ROUTER_REPLAY_AGREEMENT_ENV, "0").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _accumulate_agreement(
    replay_instance: Any,
    *,
    target_topk_idx: torch.Tensor,
    computed_topk_idx: torch.Tensor,
    fallback_mask: torch.Tensor,
) -> None:
    """Add this forward's matched and replayed expert counts, split prompt/generated."""
    generated_rows = getattr(replay_instance, _AGREEMENT_ROWS_ATTR, None)
    if generated_rows is None:
        return
    if generated_rows.shape[0] != target_topk_idx.shape[0]:
        raise ValueError(
            f"router replay agreement rows {generated_rows.shape[0]} do not match "
            f"the replayed rows {target_topk_idx.shape[0]}"
        )
    replayed = (~fallback_mask.squeeze(-1)).to(torch.float64)
    # Replayed experts the router would have picked too, per row.
    matched = (
        (target_topk_idx.unsqueeze(-1) == computed_topk_idx.unsqueeze(-2))
        .any(dim=-1)
        .sum(dim=-1)
        .to(torch.float64)
    )
    category = generated_rows.to(device=target_topk_idx.device, dtype=torch.long)
    sums = torch.stack(
        (
            replayed.new_zeros(2).index_add_(0, category, matched * replayed),
            replayed.new_zeros(2).index_add_(
                0, category, replayed * target_topk_idx.shape[-1]
            ),
        ),
        dim=-1,
    )
    previous = getattr(replay_instance, _AGREEMENT_SUMS_ATTR, None)
    setattr(
        replay_instance,
        _AGREEMENT_SUMS_ATTR,
        sums if previous is None else previous + sums,
    )


def pop_router_replay_agreement(model: Any) -> dict[int, tuple[float, float]]:
    """Return and reset each router's agreement as ``{layer: (prompt, generated)}``.

    Agreement is the fraction of replayed experts the router's own top-k also
    picks; NaN where no row of that kind was replayed.
    """
    layers, sums = [], []
    for replay_instance, layer_number in _router_replay_instances_for_model(model):
        layer_sums = getattr(replay_instance, _AGREEMENT_SUMS_ATTR, None)
        setattr(replay_instance, _AGREEMENT_SUMS_ATTR, None)
        if layer_sums is not None:
            layers.append(layer_number)
            sums.append(layer_sums)
    if not sums:
        return {}
    # One host copy for all layers.
    host_sums = torch.stack(sums).cpu()
    agreement = host_sums[..., 0] / host_sums[..., 1]
    return {
        layer: (float(row[0]), float(row[1])) for layer, row in zip(layers, agreement)
    }


def format_router_replay_agreement(
    stage: str, agreement: dict[int, tuple[float, float]]
) -> str:
    """One log line: mean and worst layer for prompt and generated tokens.

    "generated" is the mask given to ``set_router_replay_forward``: the trained
    tokens on the MIMO path.
    """
    parts = [f"[r3-agreement] stage={stage} layers={len(agreement)}"]
    for column, name in ((0, "prompt"), (1, "generated")):
        values = {
            layer: pair[column]
            for layer, pair in agreement.items()
            if pair[column] == pair[column]
        }
        if not values:
            parts.append(f"{name}=n/a")
            continue
        worst = min(values, key=values.__getitem__)
        parts.append(
            f"{name}_mean={sum(values.values()) / len(values):.4f} "
            f"{name}_min={values[worst]:.4f}@layer{worst}"
        )
    parts.append("(generated = trained tokens)")
    return " ".join(parts)


def _validate_replay_tensor(
    replay_tensor: torch.Tensor,
    model_config: Any,
    *,
    layer_number: int,
    payload_idx: int,
) -> None:
    if replay_tensor.numel() == 0 or not _router_replay_validation_enabled():
        return

    missing_route_mask = replay_tensor.eq(_MISSING_ROUTE_SENTINEL).all(dim=-1)
    partial_missing_mask = replay_tensor.lt(0).any(dim=-1) & ~missing_route_mask
    if bool(partial_missing_mask.any().item()):
        bad_row = int(partial_missing_mask.nonzero()[0].item())
        bad_sample = replay_tensor[bad_row].detach().cpu().tolist()
        raise ValueError(
            "routed_experts fallback rows must use the all--1 sentinel. "
            f"layer_number={layer_number}, payload_idx={payload_idx}, "
            f"row={bad_row}, sample={bad_sample}, shape={tuple(replay_tensor.shape)}"
        )

    replay_tensor = replay_tensor[~missing_route_mask]
    if replay_tensor.numel() == 0:
        return

    sorted_indices = replay_tensor.sort(dim=-1).values
    duplicate_mask = sorted_indices[..., 1:] == sorted_indices[..., :-1]
    has_duplicate_topk = duplicate_mask.any()
    if bool(has_duplicate_topk.item()):
        duplicate_row = int(duplicate_mask.any(dim=-1).nonzero()[0].item())
        duplicate_sample = replay_tensor[duplicate_row].detach().cpu().tolist()
        raise ValueError(
            "routed_experts contains duplicate expert ids within a token's top-k "
            "selection. Missing or padded routed_experts rows must use a valid "
            "dummy top-k route, not repeated zeros. "
            f"layer_number={layer_number}, payload_idx={payload_idx}, "
            f"row={duplicate_row}, sample={duplicate_sample}, "
            f"shape={tuple(replay_tensor.shape)}"
        )

    num_moe_experts = getattr(model_config, "num_moe_experts", None)
    if num_moe_experts is None:
        return

    min_expert = int(replay_tensor.min().item())
    max_expert = int(replay_tensor.max().item())
    if min_expert < 0 or max_expert >= int(num_moe_experts):
        raise ValueError(
            "routed_experts contains expert ids outside Megatron's expert range: "
            f"min={min_expert}, max={max_expert}, num_moe_experts={num_moe_experts}, "
            f"layer_number={layer_number}, payload_idx={payload_idx}, "
            f"shape={tuple(replay_tensor.shape)}"
        )


def _install_missing_route_fallback_patch() -> None:
    from megatron.core.transformer.moe.router_replay import (
        RouterReplay,
        RouterReplayAction,
    )

    if getattr(RouterReplay.get_replay_topk, _MISSING_ROUTE_FALLBACK_PATCH_ATTR, False):
        return

    original_get_replay_topk = RouterReplay.get_replay_topk
    expected_non_receiver_params = [
        "scores",
        "topk",
        "num_groups",
        "group_topk",
        "default_compute_topk",
    ]
    actual_params = list(inspect.signature(original_get_replay_topk).parameters)
    # Wrapper receiver names are arbitrary; guard only Megatron's callable API.
    actual_non_receiver_params = actual_params[1:]
    if actual_non_receiver_params != expected_non_receiver_params:
        raise RuntimeError(
            "Unsupported Megatron RouterReplay.get_replay_topk signature for "
            "NeMo RL missing-route fallback patch: "
            f"expected_non_receiver_params={expected_non_receiver_params}, "
            f"actual={actual_params}. "
            "Update nemo_rl.models.megatron.router_replay before enabling "
            "policy.router_replay.enabled."
        )

    @wraps(original_get_replay_topk)
    def wrapped_get_replay_topk(
        replay_instance: Any,
        scores: torch.Tensor,
        topk: int,
        num_groups: Optional[int] = None,
        group_topk: Optional[int] = None,
        default_compute_topk: Optional[Any] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        action = getattr(replay_instance, "router_replay_action", None)
        if action not in {
            RouterReplayAction.REPLAY_FORWARD,
            RouterReplayAction.REPLAY_BACKWARD,
        }:
            return original_get_replay_topk(
                replay_instance,
                scores,
                topk,
                num_groups,
                group_topk,
                default_compute_topk,
            )

        # A forward below stores its resolved indices as the backward queue entry,
        # so backward entries hold no sentinels and replay as they are.
        target_topk_idx = getattr(replay_instance, "target_topk_idx", None)
        if action == RouterReplayAction.REPLAY_BACKWARD or target_topk_idx is None:
            return original_get_replay_topk(
                replay_instance,
                scores,
                topk,
                num_groups,
                group_topk,
                default_compute_topk,
            )

        if default_compute_topk is None:
            raise RuntimeError(
                "RouterReplay missing-route fallback requires default_compute_topk."
            )

        # Sync-free: every replayed sample ends in a sentinel row (its final token
        # has no route), so the fallback always runs; select per row on device
        # instead of asking the host whether any row is missing.
        target_topk_idx = target_topk_idx.to(scores.device)
        _, default_indices = default_compute_topk(
            scores,
            topk,
            num_groups=num_groups,
            group_topk=group_topk,
        )
        fallback_mask = target_topk_idx.eq(_MISSING_ROUTE_SENTINEL).all(
            dim=-1, keepdim=True
        )
        _accumulate_agreement(
            replay_instance,
            target_topk_idx=target_topk_idx,
            computed_topk_idx=default_indices,
            fallback_mask=fallback_mask,
        )
        effective_topk_idx = torch.where(
            fallback_mask, default_indices, target_topk_idx
        )
        probs = scores.gather(1, effective_topk_idx)

        replay_backward_list = getattr(replay_instance, "replay_backward_list", [])
        if replay_backward_list:
            replay_backward_list[-1] = effective_topk_idx.detach()
        return probs, effective_topk_idx

    setattr(wrapped_get_replay_topk, _MISSING_ROUTE_FALLBACK_PATCH_ATTR, True)
    RouterReplay.get_replay_topk = wrapped_get_replay_topk


def _get_tensor_model_parallel_world_size() -> int:
    from megatron.core import parallel_state

    return int(parallel_state.get_tensor_model_parallel_world_size())


def _get_tensor_model_parallel_rank() -> int:
    from megatron.core import parallel_state

    return int(parallel_state.get_tensor_model_parallel_rank())


def _split_for_sequence_parallel(
    model_config: Any, routed_experts: torch.Tensor
) -> torch.Tensor:
    if not getattr(model_config, "sequence_parallel", False):
        return routed_experts

    tp_size = _get_tensor_model_parallel_world_size()
    if tp_size == 1:
        return routed_experts
    if routed_experts.shape[0] % tp_size != 0:
        raise ValueError(
            "routed_experts token axis must be divisible by tensor parallel size "
            "when sequence_parallel is enabled: "
            f"tokens={routed_experts.shape[0]}, tp_size={tp_size}"
        )

    tp_rank = _get_tensor_model_parallel_rank()
    token_chunk = routed_experts.shape[0] // tp_size
    token_start = tp_rank * token_chunk
    token_end = token_start + token_chunk
    return routed_experts[token_start:token_end].contiguous()


def build_router_replay_tensors(
    model: Any,
    routed_experts: torch.Tensor,
) -> list[torch.Tensor]:
    """Build MCore RouterReplay tensors in model-local router order."""
    return [
        replay_tensor
        for _, replay_tensor in build_router_replay_assignments(model, routed_experts)
    ]


def build_router_replay_assignments(
    model: Any,
    routed_experts: torch.Tensor,
) -> list[tuple[Any, torch.Tensor]]:
    """Pair model-owned MCore RouterReplay instances with their replay tensors."""
    local_routed_experts = _normalize_routed_experts_for_mcore(routed_experts)
    if local_routed_experts.dim() != 3:
        raise ValueError(
            "normalized routed_experts must have shape [T, num_moe_layers, topk]"
        )

    model_config = _unwrap_model_config(model)
    if model_config is None:
        raise ValueError("Could not locate Megatron model config for router replay.")

    local_routed_experts = _split_for_sequence_parallel(
        model_config, local_routed_experts
    )
    layout = router_replay_layout(model_config)
    global_moe_layers = list(layout.moe_layer_numbers)
    num_payload_layers = int(local_routed_experts.shape[1])
    payload_columns = layout.moe_column_indices(num_payload_layers)
    if payload_columns is None:
        raise ValueError(
            "routed_experts layer axis does not match a supported payload layout: "
            f"payload={num_payload_layers}, "
            f"supported widths={sorted(layout.payload_layouts())}"
        )
    moe_layer_to_payload_idx = dict(zip(global_moe_layers, payload_columns))
    model_instances = _router_replay_instances_for_model(model)
    if len(model_instances) == 0:
        local_moe_layers = _local_layer_numbers_for_model(model).intersection(
            global_moe_layers
        )
        if not local_moe_layers:
            return []
        raise ValueError(
            "Could not find any model-owned RouterReplay instances for local MoE "
            f"layers {sorted(local_moe_layers)}. Ensure Megatron was initialized "
            "with moe_enable_routing_replay=True."
        )

    payload_indices = []
    for _, layer_number in model_instances:
        if layer_number not in moe_layer_to_payload_idx:
            raise ValueError(
                f"Router layer {layer_number} is not present in MoE layer pattern "
                f"{global_moe_layers}."
            )
        payload_indices.append(moe_layer_to_payload_idx[layer_number])
    # One cast and one copy for all local layers, laid out layer-major so each
    # layer's targets are a contiguous view.
    replay_tensors = (
        local_routed_experts.index_select(
            1,
            torch.tensor(payload_indices, device=local_routed_experts.device),
        )
        .to(dtype=torch.long)
        .transpose(0, 1)
        .contiguous()
    )

    replay_assignments = []
    for local_idx, (replay_instance, layer_number) in enumerate(model_instances):
        payload_idx = payload_indices[local_idx]
        replay_tensor = replay_tensors[local_idx]
        setattr(replay_instance, "_nrl_layer_number", layer_number)
        _validate_replay_tensor(
            replay_tensor,
            model_config,
            layer_number=layer_number,
            payload_idx=payload_idx,
        )
        trace_router_replay_assignment(
            layer_number=layer_number,
            payload_idx=payload_idx,
            replay_tensor=replay_tensor,
        )
        replay_assignments.append(
            (
                replay_instance,
                replay_tensor,
            )
        )

    return replay_assignments


def set_router_replay_forward(
    model: Any,
    routed_experts: torch.Tensor,
    *,
    generated_tokens: Optional[torch.Tensor] = None,
) -> None:
    """Arm every router to replay ``routed_experts`` in the next forward.

    ``generated_tokens`` (same leading layout as ``routed_experts``, True on
    generated tokens) splits the opt-in agreement measurement
    (``NRL_R3_AGREEMENT``) into prompt and generated tokens. The MIMO forward
    passes its loss mask here, so "generated" means trained tokens: every token
    of a sample with ``sample_mask == 0`` and every special token in a response
    counts as a prompt row.
    """
    from megatron.core.transformer.moe.router_replay import RouterReplayAction

    _install_missing_route_fallback_patch()
    generated_rows = None
    if generated_tokens is not None and router_replay_agreement_enabled():
        model_config = _unwrap_model_config(model)
        if model_config is None:
            raise ValueError(
                "Could not locate Megatron model config for router replay."
            )
        # Lay the token flags out exactly like the routes: [tokens, 1, 1].
        token_rows = _normalize_routed_experts_for_mcore(
            generated_tokens[..., None, None]
        )
        generated_rows = _split_for_sequence_parallel(model_config, token_rows)[:, 0, 0]
    for replay_instance, replay_tensor in build_router_replay_assignments(
        model, routed_experts
    ):
        setattr(replay_instance, _AGREEMENT_ROWS_ATTR, generated_rows)
        replay_instance.set_target_indices(replay_tensor)
        trace_router_replay_action(
            action="replay_forward",
            layer_number=getattr(replay_instance, "_nrl_layer_number", None),
            replay_tensor=replay_tensor,
            replay_backward_list_len=len(
                getattr(replay_instance, "replay_backward_list", [])
            ),
        )
        replay_instance.set_router_replay_action(RouterReplayAction.REPLAY_FORWARD)


def set_router_replay_backward(model: Any) -> None:
    from megatron.core.transformer.moe.router_replay import RouterReplayAction

    for replay_instance, _ in _router_replay_instances_for_model(model):
        replay_backward_list = getattr(replay_instance, "replay_backward_list", [])
        next_replay_tensor = replay_backward_list[0] if replay_backward_list else None
        trace_router_replay_action(
            action="replay_backward",
            layer_number=getattr(replay_instance, "_nrl_layer_number", None),
            replay_tensor=next_replay_tensor,
            replay_backward_list_len=len(replay_backward_list),
        )
        replay_instance.set_router_replay_action(RouterReplayAction.REPLAY_BACKWARD)


def clear_router_replay(model: Optional[Any] = None) -> None:
    from megatron.core.transformer.moe.router_replay import RouterReplay

    if model is None:
        RouterReplay.clear_global_router_replay_action()
        RouterReplay.clear_global_indices()
        return

    for replay_instance, _ in _router_replay_instances_for_model(model):
        replay_instance.clear_router_replay_action()
        replay_instance.clear_indices()
        setattr(replay_instance, _AGREEMENT_ROWS_ATTR, None)


def clear_global_router_replay_instances() -> None:
    from megatron.core.transformer.moe.router_replay import RouterReplay

    RouterReplay.clear_global_router_replay_instances()


def reset_global_router_replay_instances_for_model(model: Any) -> None:
    """Point MInf's process-wide router registry at ``model``'s routers.

    MInf records routes only through ``RouterReplay.global_router_replay_instances``:
    the route buffer takes its layer count from ``len()`` of that list and
    ``RECORD`` is broadcast to its members. The list is process-wide, so a
    colocated worker that also built a reference model has either emptied it
    (``setup_reference_model_state`` clears it in ``finally``) or left both
    models' routers in it. Call before the inference engine is constructed:
    the engine captures CUDA graphs and sizes the route buffer from the list.

    MTP routers are skipped by default (``NRL_ROUTER_REPLAY_EXCLUDE_MTP``),
    matching the layer count the trainer replays.
    """
    from megatron.core.transformer.moe.router_replay import RouterReplay

    instances = [replay for replay, _ in _router_replay_instances_for_model(model)]
    if not instances:
        raise RuntimeError(
            "router replay is enabled but the served model has no RouterReplay "
            "instances; MInf cannot record routing indices for it"
        )
    RouterReplay.global_router_replay_instances[:] = instances
