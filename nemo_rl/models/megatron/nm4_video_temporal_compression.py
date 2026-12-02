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

"""NM4 video temporal compression on the Megatron MIMO policy.

``policy.megatron_cfg.mimo.video_temporal_compression`` sets the tubelet size T
of the Nemotron4 (NM4) vision encoder: it embeds each tubelet of T consecutive
video frames as one set of vision tokens, through a video patch embedder
separate from the image one.

This module holds the config block, the SFT v2 driver check, and the Megatron
setup hooks. It imports no Megatron Bridge or Megatron Core code at module
level, so the driver, which has neither, can import it.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from functools import wraps
from typing import TYPE_CHECKING, Annotated, Any, Optional

import torch
import yaml
from pydantic import BaseModel, Field

from nemo_rl.data.energon.config import EnergonTaskEncoderOptions
from nemo_rl.utils.path_utils import open_path, path_exists, resolve_iter_dir_from_root

if TYPE_CHECKING:
    from megatron.bridge.models.megatron_mimo.conversion import MegatronMIMOBridge

# Where the block lives, for error messages.
VIDEO_TEMPORAL_COMPRESSION_KEY = "policy.megatron_cfg.mimo.video_temporal_compression"


class VideoTemporalCompressionConfig(BaseModel, extra="forbid"):
    """Opt-in video tubelet compression for the NM4 vision encoder.

    Each tubelet of ``temporal_patch_size`` consecutive video frames becomes one
    set of vision tokens through a video patch embedder separate from the image
    one. NeMo-RL applies this block in memory to the HF configs that build the
    model provider and import the HF weights, and through ``model_overrides`` on
    the Megatron ``pretrained_checkpoint`` path. ``hf_config_overrides`` cannot
    carry it: transformers drops config keys that the config class does not
    declare, without a warning. Without the block the model keeps the T of its
    source checkpoint: T=1 for every checkpoint trained without it.
    """

    # Tubelet size T. Must equal data.energon.task_encoder.options.temporal_patch_size
    # (SFT v2 checks it); interpolate that option so T is set in one place.
    # The bound copies Bridge's SUPPORTED_VIDEO_TEMPORAL_PATCH_SIZES in
    # megatron/bridge/models/nemotron4/modeling_nemotron4_vl.py (the driver cannot
    # import Bridge); an mcore unit test fails when the two differ.
    temporal_patch_size: Annotated[int, Field(strict=True, ge=1, le=2)]
    # Lazy init: when the checkpoint has no video patch embedder and its own config
    # declares T=1, build it from the image patch embedder (W / T, repeated T times
    # along the input channels). A checkpoint that has the module always loads it,
    # and one whose config declares T>1 but lacks the module always raises.
    init_missing_video_embedder: bool = False


def resolve_video_temporal_compression(
    policy_config: Mapping[str, Any],
) -> VideoTemporalCompressionConfig | None:
    """Parse ``policy.megatron_cfg.mimo.video_temporal_compression`` (None when absent).

    The MIMO block is a plain dict, or a parsed MIMOSFTConfig after MasterConfig
    validation. Only the video block is parsed here, so a MIMO block that this
    function does not need stays unvalidated, as before.
    """
    mimo = (policy_config.get("megatron_cfg") or {}).get("mimo")
    if mimo is None:
        return None
    if isinstance(mimo, Mapping):
        raw_config = mimo.get("video_temporal_compression")
    else:
        raw_config = getattr(mimo, "video_temporal_compression", None)
    if raw_config is None:
        return None
    return VideoTemporalCompressionConfig.model_validate(raw_config)


# Fields of Bridge's Nemotron4VLModelProvider that only the block may set (not
# policy.megatron_cfg.model_overrides): add_video_temporal_compression_overrides
# writes them. The driver cannot import Bridge to read them off the provider; an
# mcore unit test fails when this tuple, the overrides and the provider differ.
VIDEO_TEMPORAL_COMPRESSION_PROVIDER_FIELDS = (
    "video_temporal_patch_size",
    "temporal_ckpt_compat",
)


def check_no_video_temporal_compression_model_overrides(
    model_overrides: Mapping[str, Any] | None,
) -> None:
    """Reject the NM4 video fields in ``policy.megatron_cfg.model_overrides``.

    model_overrides reach the model provider but not the HF import bridge. T set
    there builds a video embedder that the import has no mapping for ("No mapping
    found"), and a lazy-init flag set there never reaches the import.
    """
    names = sorted(
        set(model_overrides or {}) & set(VIDEO_TEMPORAL_COMPRESSION_PROVIDER_FIELDS)
    )
    if names:
        raise ValueError(
            f"policy.megatron_cfg.model_overrides sets {names}. Set the NM4 video "
            f"tubelet size and the lazy init in {VIDEO_TEMPORAL_COMPRESSION_KEY} "
            "(temporal_patch_size, init_missing_video_embedder): model_overrides "
            "does not reach the HF weight import."
        )


def run_config_video_temporal_patch_size(path: str) -> int:
    """T in a Megatron Bridge checkpoint's run_config.yaml, 1 when it declares none.

    ``path`` is an iteration directory or a checkpoint root (with a
    latest_checkpointed_iteration.txt tracker or iter_* directories), local or
    ``msc://``. A MIMO checkpoint keeps the NM4 provider under
    ``model.standard_provider``.

    Raises:
        FileNotFoundError: If ``path`` has no run_config.yaml to read.
        ValueError: If the tracker holds neither an integer nor ``release``.
    """
    run_config = os.path.join(path, "run_config.yaml")
    if not path_exists(run_config):
        iter_dir = resolve_iter_dir_from_root(
            path,
            f"{path!r} has no run_config.yaml, latest_checkpointed_iteration.txt or "
            "iter_* directory, so its video_temporal_patch_size cannot be checked.",
            config_key="checkpoint",
        )
        run_config = os.path.join(iter_dir, "run_config.yaml")
        if not path_exists(run_config):
            raise FileNotFoundError(
                f"{path!r} resolves to the iteration directory {iter_dir!r}, which has "
                "no run_config.yaml, so its video_temporal_patch_size cannot be "
                "checked."
            )
    with open_path(run_config) as f:
        model = (yaml.safe_load(f) or {}).get("model") or {}
    provider = model.get("standard_provider") or model
    value = provider.get("video_temporal_patch_size")
    return 1 if value is None else int(value)


def video_t_transition_error(
    source_t: int, model_t: int, *, resume: bool, init_missing: bool
) -> str | None:
    """Why weights saved with tubelet size ``source_t`` cannot load into a T=``model_t`` model.

    Returns None when they can. Every place that loads NM4 weights applies these
    rules (``resume``: a training resume with optimizer state; ``init_missing``:
    the lazy init of a missing video patch embedder is on):

    - Same T: the weights load as they are.
    - Resume with another T: raise. A resume loads the optimizer state of the
      saved modules and keeps the step, so it cannot add or drop the video patch
      embedder.
    - Source T>1, another model T: raise. The trained video patch embedder fits
      only its own T.
    - Source T=1, model T>1: the source has no video patch embedder. The lazy
      init derives it from the image patch embedder; without it, raise.
    """
    if source_t == model_t:
        return None
    saved = (
        f"The checkpoint was saved with video_temporal_patch_size={source_t}, but "
        f"this run builds the NM4 vision encoder with T={model_t}."
    )
    if resume:
        return (
            f"{saved} A resume cannot change T: it loads the optimizer state of the "
            "saved modules, and a T>1 checkpoint loaded with T=1 would drop its "
            f"trained video_patch_embed. Keep {VIDEO_TEMPORAL_COMPRESSION_KEY} as "
            "the saved run had it. To start T>1 from a T=1 checkpoint, use a new "
            "checkpoint_dir with policy.pretrained_checkpoint (format "
            "megatron_bridge) pointing at it, or the HF checkpoint, and "
            "init_missing_video_embedder=true."
        )
    if source_t > 1:
        return (
            f"{saved} Its trained video patch embedder fits only its own T; use "
            "the checkpoint's T."
        )
    if not init_missing:
        return (
            f"{saved} It has no video_patch_embed. Set "
            f"{VIDEO_TEMPORAL_COMPRESSION_KEY}.init_missing_video_embedder=true to "
            "derive it from the image patch embedder."
        )
    return None


# ---------------------------------------------------------------------------
# SFT v2 driver check
# ---------------------------------------------------------------------------


def _hf_config_video_temporal_patch_size(model_name: str) -> int:
    """T declared at the top level of an HF config, 1 when it declares none.

    The policy workers read the same config to build the model, so a driver that
    cannot read it reports the error here instead of assuming a T.

    Raises:
        ValueError: If the local config.json cannot be read or parsed.
    """
    config_path = os.path.join(model_name, "config.json")
    if os.path.isfile(config_path):
        try:
            with open(config_path) as f:
                value = json.load(f).get("video_temporal_patch_size")
        except (OSError, json.JSONDecodeError) as e:
            raise ValueError(
                f"Could not read the HF config of {model_name!r}: {e}"
            ) from e
    else:
        from transformers import AutoConfig

        value = getattr(
            AutoConfig.from_pretrained(model_name, trust_remote_code=True),
            "video_temporal_patch_size",
            None,
        )
    return 1 if value is None else int(value)


def _policy_video_temporal_patch_size(policy: Mapping[str, Any]) -> int:
    """T the policy workers build the NM4 vision encoder with.

    Follows setup_model_config: the block wins (the workers check the built
    provider against it), then the source checkpoint's own config.
    model_overrides cannot set T.
    """
    video_tc = resolve_video_temporal_compression(policy)
    if video_tc is not None:
        return video_tc.temporal_patch_size
    pretrained = policy.get("pretrained_checkpoint")
    if pretrained is not None and pretrained["format"] == "megatron_bridge":
        return run_config_video_temporal_patch_size(pretrained["path"])
    return _hf_config_video_temporal_patch_size(policy["model_name"])


def check_sft_v2_video_temporal_patch_size(
    policy: Mapping[str, Any], task_encoder: Any
) -> None:
    """Require the NM4 encoder and the NM4 task encoder to use the same tubelet size.

    The task encoder counts one set of vision tokens per tubelet of T frames, and
    the encoder emits one per tubelet of its own T. A mismatch breaks the token
    counts, or pairs a trained video embedder with the wrong frame grouping.
    Only the NM4 task encoder counts tokens per tubelet, so T>1 requires it.
    """
    model_overrides = policy["megatron_cfg"].get("model_overrides")
    if isinstance(model_overrides, Mapping):
        check_no_video_temporal_compression_model_overrides(model_overrides)
    task_encoder_name = getattr(task_encoder, "name", None)
    if task_encoder_name != "nemotron4_multimodal":
        video_tc = resolve_video_temporal_compression(policy)
        if video_tc is not None and video_tc.temporal_patch_size > 1:
            raise ValueError(
                f"{VIDEO_TEMPORAL_COMPRESSION_KEY}.temporal_patch_size="
                f"{video_tc.temporal_patch_size} needs data.energon.task_encoder."
                "name=nemotron4_multimodal, the only task encoder that counts "
                f"vision tokens per tubelet; got {task_encoder_name!r}."
            )
        return
    options = getattr(task_encoder, "options", None) or {}
    default_t = EnergonTaskEncoderOptions.model_fields["temporal_patch_size"].default
    data_t = options.get("temporal_patch_size", default_t)
    model_t = _policy_video_temporal_patch_size(policy)
    if model_t != data_t:
        raise ValueError(
            f"The NM4 vision encoder groups video frames in tubelets of {model_t}, "
            "but data.energon.task_encoder.options.temporal_patch_size="
            f"{data_t}. They must match. For T>1, set "
            f"{VIDEO_TEMPORAL_COMPRESSION_KEY}.temporal_patch_size to "
            "${data.energon.task_encoder.options.temporal_patch_size}; for T=1, set "
            f"the data option to 1 explicitly (it defaults to {default_t})."
        )


# ---------------------------------------------------------------------------
# Megatron setup hooks (policy workers)
# ---------------------------------------------------------------------------


def _set_hf_config_attr(hf_config: Any, name: str, value: Any) -> bool:
    """Set ``name`` on an HF config object whose class may not declare it.

    The NM4 remote-code config classes are ``@strict`` dataclasses without the
    video fields. If their ``__setattr__`` rejects the name, write the instance
    attribute directly. Returns True when that fallback was needed.
    """
    used_fallback = False
    try:
        setattr(hf_config, name, value)
    except Exception as e:  # strict validators raise library-specific types
        used_fallback = True
        print(
            f"  ⚠ {type(hf_config).__name__} rejected {name}={value!r} "
            f"({type(e).__name__}: {e}); setting it with object.__setattr__.",
            flush=True,
        )
        object.__setattr__(hf_config, name, value)
    if getattr(hf_config, name, None) != value:
        raise RuntimeError(
            f"Could not set {name}={value!r} on {type(hf_config).__name__}; it reads "
            f"back {getattr(hf_config, name, None)!r}."
        )
    return used_fallback


def apply_video_temporal_compression_to_hf_config(
    hf_config: Any,
    video_tc: Optional[VideoTemporalCompressionConfig],
    *,
    imports_weights: bool = False,
) -> int:
    """Apply the block to an in-memory HF config.

    Returns the tubelet size T that the config declared before this call (the
    source T, 1 when it declares none). The Bridge lazy-init rules use it to tell
    a T=1 checkpoint (derive the missing video embedder) from a T>1 checkpoint
    that lost it (raise). ``imports_weights`` is True when the HF weights of this
    config are loaded next; the provider build, refit and HF export load none,
    so for them only the source T has to fit.
    """
    source_t = getattr(hf_config, "video_temporal_patch_size", None)
    source_t = 1 if source_t is None else int(source_t)
    if video_tc is None:
        return source_t
    error = video_t_transition_error(
        source_t,
        video_tc.temporal_patch_size,
        resume=False,
        init_missing=video_tc.init_missing_video_embedder or not imports_weights,
    )
    if error is not None:
        raise ValueError(f"HF config {type(hf_config).__name__}: {error}")
    # Bridge's separate_video_embedder default (True) and its check of it for T>1
    # cover the video patch embedder layout.
    _set_hf_config_attr(
        hf_config, "video_temporal_patch_size", video_tc.temporal_patch_size
    )
    return source_t


def apply_video_temporal_compression_to_import_bridge(
    bridge: MegatronMIMOBridge, video_tc: VideoTemporalCompressionConfig
) -> None:
    """Prepare a MIMO HF import bridge for the block.

    MIMO only: ``bridge`` must be a ``MegatronMIMOBridge``. A plain
    ``AutoBridge`` has no ``source_bridge``.

    Call after ``from_hf_pretrained`` and before ``load_hf_weights``. The route
    mapping registries are built inside ``load_hf_weights``: it binds the
    per-model bridge's ``hf_config`` to ``bridge.hf_pretrained.config`` and then
    builds each route registry from it, so they see the T set here. The import
    options go through Bridge's declared API: ``MegatronMIMOBridge.source_bridge``
    is the per-model bridge that ``load_hf_weights`` uses, and
    ``Nemotron4Bridge.configure_video_patch_import`` sets them on it. The route
    bridges are shallow copies of it and keep them.
    """
    source_t = apply_video_temporal_compression_to_hf_config(
        bridge.hf_pretrained.config, video_tc, imports_weights=True
    )
    source_bridge = bridge.source_bridge
    source_bridge.configure_video_patch_import(
        temporal_ckpt_compat=video_tc.init_missing_video_embedder,
        source_video_temporal_patch_size=source_t,
    )
    print(
        f"  ✓ Video temporal compression: T={video_tc.temporal_patch_size} "
        f"(source checkpoint T={source_t}), init_missing_video_embedder="
        f"{video_tc.init_missing_video_embedder} on {type(source_bridge).__name__}",
        flush=True,
    )


def add_video_temporal_compression_overrides(
    model_cfg: Any,
    model_overrides: Optional[dict[str, Any]],
    video_tc: VideoTemporalCompressionConfig,
    *,
    set_patch_size: bool,
) -> dict[str, Any]:
    """Return ``model_overrides`` plus the provider fields of the block.

    ``set_patch_size`` is False when the provider was built from an HF config that
    already carries T, so the provider's own T is checked instead of overridden.
    It is True on the Megatron pretrained_checkpoint path, where the provider comes
    from the source run_config.yaml: T and the lazy-init flag come from the block. The
    source T is checked against the model T once, before the model is built, in
    check_mimo_checkpoint_video_temporal_patch_size: only that check knows
    whether the run resumes from checkpoint.load instead.
    """
    missing = [
        name
        for name in VIDEO_TEMPORAL_COMPRESSION_PROVIDER_FIELDS
        if not hasattr(model_cfg, name)
    ]
    if missing:
        raise ValueError(
            f"{VIDEO_TEMPORAL_COMPRESSION_KEY} needs a Nemotron4 Megatron Bridge "
            f"provider with video temporal compression; {type(model_cfg).__name__} "
            f"has no field(s) {missing}."
        )
    block_overrides: dict[str, Any] = {
        "temporal_ckpt_compat": video_tc.init_missing_video_embedder
    }
    if set_patch_size:
        block_overrides["video_temporal_patch_size"] = video_tc.temporal_patch_size
    # check_no_video_temporal_compression_model_overrides keeps these names out
    # of the user's model_overrides.
    return {**(model_overrides or {}), **block_overrides}


def check_provider_video_temporal_patch_size(
    model_cfg: Any, video_tc: VideoTemporalCompressionConfig
) -> None:
    """Fail at setup when the provider does not build the requested T."""
    provider_t = getattr(model_cfg, "video_temporal_patch_size", None)
    if provider_t != video_tc.temporal_patch_size:
        raise ValueError(
            f"{type(model_cfg).__name__}.video_temporal_patch_size={provider_t!r}, but "
            f"{VIDEO_TEMPORAL_COMPRESSION_KEY}.temporal_patch_size="
            f"{video_tc.temporal_patch_size}. The Bridge provider did not take T "
            "from the HF config."
        )


def check_mimo_checkpoint_video_temporal_patch_size(
    policy_cfg: Mapping[str, Any],
    megatron_cfg: Any,
    *,
    direct_hf: bool,
    resume_exists: bool,
) -> None:
    """Check a Megatron checkpoint's T against the model T before the model is built.

    The checkpoint's run_config.yaml records its tubelet size T, and
    video_t_transition_error applies the rules: the resume checkpoint
    (``checkpoint.load`` exists) or else the megatron_bridge
    ``pretrained_checkpoint`` (finetune path). On that finetune path, a T=1 source
    starts a T>1 run with ``init_missing_video_embedder``: Bridge drops the absent
    ``video_patch_embed`` keys from the dist-ckpt request
    (``_drop_missing_video_patch_embed_keys``), and the encoder's load hook derives
    the weight from the loaded image patch embedder before the main params are
    built. The finetune path starts a new run: it resets the step count, the LR
    schedule, the optimizer moments and the RNG, and the data state starts fresh
    in the new checkpoint_dir. Also:

    - ``megatron_lm`` ``pretrained_checkpoint`` with T>1: not supported.
    - ``pretrained_checkpoint.load_weights=false`` (no path to load): nothing to check.

    The checks run on every worker; the notes print on global rank 0 only.
    """
    pretrained = policy_cfg.get("pretrained_checkpoint")
    if not resume_exists and (direct_hf or pretrained is None):
        return
    standard_provider = megatron_cfg.model.standard_provider
    model_t = int(getattr(standard_provider, "video_temporal_patch_size", 1))
    if not resume_exists and pretrained["format"] == "megatron_lm":
        if model_t > 1:
            raise NotImplementedError(
                "A Megatron-LM pretrained_checkpoint has no NM4 video_patch_embed and "
                "no run_config.yaml that records its T, and the lazy init of "
                f"video_patch_embed supports only megatron_bridge checkpoints. For "
                f"video_temporal_patch_size={model_t}, start from a megatron_bridge "
                "pretrained_checkpoint or from the HF checkpoint (pretrained_checkpoint: "
                f"null), with {VIDEO_TEMPORAL_COMPRESSION_KEY}."
                "init_missing_video_embedder=true."
            )
        return
    path = (
        megatron_cfg.checkpoint.load
        if resume_exists
        else megatron_cfg.checkpoint.pretrained_checkpoint
    )
    if path is None:
        # pretrained_checkpoint.load_weights=false: setup cleared the path and
        # nothing is loaded, so there is no checkpoint T to compare.
        return
    rank0 = not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
    try:
        source_t = run_config_video_temporal_patch_size(path)
    except FileNotFoundError:
        if model_t == 1:
            # A T=1 model builds no video module, so there is nothing to protect;
            # Bridge's own checkpoint load reports a checkpoint it cannot read.
            return
        raise
    error = video_t_transition_error(
        source_t,
        model_t,
        resume=resume_exists,
        init_missing=bool(getattr(standard_provider, "temporal_ckpt_compat", False)),
    )
    if error is not None:
        source = "checkpoint.load" if resume_exists else "policy.pretrained_checkpoint"
        raise ValueError(f"{source} {path}: {error}")
    if source_t == model_t or not rank0:
        return
    print(
        f"  ⚠ Video temporal compression: policy.pretrained_checkpoint {path} was "
        f"saved with T=1 and this run builds T={model_t}. Bridge drops the absent "
        "video_patch_embed keys from the checkpoint load and the encoder derives the "
        f"weight as cat([W_image / {model_t}] * {model_t}, dim=1) from the loaded "
        "image patch embedder (init_missing_video_embedder).",
        flush=True,
    )
    print(
        "  ⚠ pretrained_checkpoint is a finetune load: it loads only the model "
        "weights. The step count, the LR schedule (warmup included), the optimizer "
        "moments (Adam and Muon) and the RNG restart from zero, and the data state "
        "starts fresh in the new checkpoint_dir.",
        flush=True,
    )


def apply_video_temporal_compression_to_refit_bridge(bridge: Any, model_t: int) -> None:
    """Give the refit and HF export bridge's in-memory HF config the model's T.

    ``model_t`` is the T of the built provider, the T the workers check. It can
    come from the block or, without it, from a T>1 source checkpoint (its
    run_config.yaml or HF config). The bridge is built from the HF config of
    policy.model_name, which may declare T=1; without the model's T its
    registry has no mapping for video_patch_embed and refit and HF export raise
    "No mapping found". A T=1 model leaves the bridge as it is.
    """
    if model_t <= 1:
        return
    apply_video_temporal_compression_to_hf_config(
        bridge.hf_pretrained.config,
        VideoTemporalCompressionConfig(temporal_patch_size=model_t),
    )


def enable_homogeneous_native_video() -> None:
    """Reuse Bridge's trained tubelet encoder in its homogeneous N4 model.

    The qualified Bridge already constructs the native encoder for T > 1,
    but its homogeneous front end accepts images only. Keep that image path
    intact and route video counts to the existing encoder with vision replicated
    across language CP ranks. The frame-wise vision CP splitter cannot split
    tubelets safely and remains explicitly unsupported for this video path.
    """
    from megatron.bridge.models.nemotron4.modeling_nemotron4_vl import (
        Nemotron4MIMOVisionEncoder,
        Nemotron4VLModel,
    )

    original = Nemotron4VLModel._encode_images
    if getattr(original, "_nrl_native_video", False):
        return

    @wraps(original)
    def encode(self, images, imgs_sizes, vision_packed_seq_params, num_frames=None):
        temporal = getattr(self, "video_temporal_patch_size", 1)
        frames = None if num_frames is None else torch.as_tensor(num_frames)
        if temporal <= 1 or frames is None or not bool((frames > 1).any()):
            return original(
                self,
                images,
                imgs_sizes,
                vision_packed_seq_params,
                num_frames=num_frames,
            )
        if self.vision_dp_over_cp:
            raise NotImplementedError(
                "Homogeneous native video requires vision_dp_over_cp=False; "
                "frame-wise vision CP splitting does not preserve tubelets"
            )
        if not isinstance(self.vision_model, Nemotron4MIMOVisionEncoder):
            raise TypeError(
                "Homogeneous native video requires the native N4 tubelet encoder"
            )
        if self.vision_projection is None:
            raise RuntimeError("Native video was provided without its vision projector")
        parameter = next(self.vision_model.parameters())
        encoded = self.vision_model(
            images.to(dtype=parameter.dtype),
            imgs_sizes=imgs_sizes.cpu(),
            packed_seq_params=vision_packed_seq_params,
            num_frames=frames,
        )
        features = encoded.squeeze(0).unsqueeze(1)
        return self.vision_projection(features).squeeze(1).contiguous()

    encode._nrl_native_video = True
    Nemotron4VLModel._encode_images = encode
