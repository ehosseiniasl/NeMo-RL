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

import math
from typing import Annotated, Any, ClassVar, Literal, Self

from pydantic import BaseModel, Field, model_validator

from nemo_rl.data.energon.multimodal.model_families import ModelFamily


class EnergonSourceConfig(BaseModel, extra="allow"):
    """One prepared Energon dataset split."""

    path: str
    split: str
    virtual_epoch_length: Annotated[int, Field(ge=0)] = 0
    limit: Annotated[int, Field(ge=1)] | None = None


class EnergonPackingOptions(BaseModel, extra="forbid"):
    """Options for task-encoder-owned sequence packing."""

    max_sequences_per_bin: Annotated[int, Field(ge=1)] | None = None
    balanced_knapsack_delta: Annotated[int, Field(ge=0)] | None = None


class EnergonPackingConfig(BaseModel, extra="forbid"):
    """One task-encoder-owned packing implementation."""

    name: str
    buffer_size: Annotated[int, Field(ge=1)]
    options: EnergonPackingOptions


class EnergonDynamicImageBudget(BaseModel, extra="forbid"):
    """Dynamic-resolution patch budget, as in the Nemotron Pixtral image processor.

    Attributes:
        min_num_patches: Fewest ViT patches per image or frame (nemotron4_processor: 1).
        max_num_patches: Most ViT patches per image (nemotron4_processor: 12100).
        downsample_factor: Pixel-shuffle factor; must be 2.
        video_target_num_patches: Patches per video frame (nemotron4_processor: 1024).
            Must be a perfect square unless video_maintain_aspect_ratio is true.
        video_maintain_aspect_ratio: Keep each frame's aspect ratio instead of a
            square grid.
    """

    min_num_patches: Annotated[int, Field(ge=1)]
    max_num_patches: Annotated[int, Field(ge=1)]
    # Embedding counts use the fixed 2x2 pixel shuffle.
    downsample_factor: Literal[2]
    video_target_num_patches: Annotated[int, Field(ge=1)]
    video_maintain_aspect_ratio: bool

    @model_validator(mode="after")
    def _validate_budget(self) -> "EnergonDynamicImageBudget":
        if self.min_num_patches > self.max_num_patches:
            raise ValueError(
                "dynamic_image_budget.min_num_patches must not exceed max_num_patches."
            )
        if not self.video_maintain_aspect_ratio and (
            math.isqrt(self.video_target_num_patches) ** 2
            != self.video_target_num_patches
        ):
            raise ValueError(
                "dynamic_image_budget.video_target_num_patches must be a perfect "
                "square when video_maintain_aspect_ratio is false."
            )
        return self


class NemotronMultimodalTaskEncoderOptions(BaseModel, extra="forbid"):
    """Settings shared by the Nemotron multimodal task encoders."""

    patch_dim: Annotated[int, Field(ge=1)] = 16
    temporal_patch_size: Annotated[int, Field(ge=1)] = 2
    prompt_format: Literal[
        "nemotron-h-5p5-reasoning", "nemotron6-moe", "processor_chat_template"
    ] = "nemotron-h-5p5-reasoning"
    thinking_trace_format: Literal["default", "normalized", "ultra"] = "normalized"
    relax_thinking_trace_check: bool = False
    packing_sequence_length: Annotated[int, Field(ge=1)] | None = None
    video_min_num_frames: Annotated[int, Field(ge=1)] = 8
    video_max_num_frames: Annotated[int, Field(ge=1)] = 32
    video_default_fps: Annotated[int, Field(ge=1)] = 2
    video_frame_temporal_jitter: bool = False
    video_aug_scale_frames_up: Annotated[int, Field(ge=1)] | None = None
    video_aug_scale_resolution_up: Annotated[int, Field(ge=1)] | None = None
    video_aug_scale_resolution_only: bool = False
    tiling_augment_prob: Annotated[float, Field(ge=0.0, le=1.0)] = 0.4
    allow_large_videos: bool = False
    video_decode_thread_count: Annotated[int, Field(ge=0)] = 8
    audio_subsampling_factor: Annotated[int, Field(ge=1)] | None = None
    audio_num_mel_bins: Annotated[int, Field(ge=1)] = 128
    audio_clip_duration_seconds: Annotated[float, Field(gt=0)] = 30.0
    min_audio_duration_seconds: Annotated[float, Field(gt=0)] = 0.1
    max_audio_duration_seconds: Annotated[float, Field(gt=0)] = 1800.0

    @model_validator(mode="after")
    def _validate_audio_settings(self) -> "NemotronMultimodalTaskEncoderOptions":
        if (
            self.audio_subsampling_factor is not None
            and self.audio_subsampling_factor & (self.audio_subsampling_factor - 1)
        ):
            raise ValueError("audio_subsampling_factor must be a power of two.")
        if self.min_audio_duration_seconds > self.audio_clip_duration_seconds:
            raise ValueError(
                "min_audio_duration_seconds must not exceed "
                "audio_clip_duration_seconds."
            )
        if self.max_audio_duration_seconds < self.audio_clip_duration_seconds:
            raise ValueError(
                "max_audio_duration_seconds must not be smaller than "
                "audio_clip_duration_seconds."
            )
        return self


class EnergonTaskEncoderOptions(NemotronMultimodalTaskEncoderOptions):
    """Settings specific to the Nemotron4 multimodal task encoder."""

    tokenizer_backend: Literal["installed", "gigatoken"] = "installed"
    fast_chat_template_lookup: bool = Field(
        default=False,
        description=(
            "Opt in to specialized standard Jinja lookups in nemotron4_multimodal "
            "with processor_chat_template or nemotron6-moe. Benchmark the selected "
            "template before enabling; fallback-heavy templates can be slower."
        ),
    )

    # Image and video-frame geometry. None means "dynamic" (patch budget) for every
    # prompt format; "hf" (processor longest_edge resize) needs processor_chat_template.
    # dynamic_image_budget overrides the budget; without it, processor_chat_template
    # uses the processor's budget or, if it has none (the NM4 HF exports), the
    # nemotron4_processor budget.
    visual_geometry: Literal["hf", "dynamic"] | None = None
    dynamic_image_budget: EnergonDynamicImageBudget | None = None
    video_frame_count_multiple: Annotated[int, Field(ge=1)] | None = None

    @model_validator(mode="after")
    def _validate_geometry(self) -> "EnergonTaskEncoderOptions":
        if (
            self.fast_chat_template_lookup
            and self.prompt_format == "nemotron-h-5p5-reasoning"
        ):
            raise ValueError(
                "fast_chat_template_lookup requires processor_chat_template or "
                "nemotron6-moe; the default template cannot benefit."
            )
        if (
            self.visual_geometry == "hf"
            and self.prompt_format != "processor_chat_template"
        ):
            raise ValueError("visual_geometry 'hf' requires processor_chat_template.")
        if self.visual_geometry == "hf" and self.dynamic_image_budget is not None:
            raise ValueError("dynamic_image_budget requires visual_geometry 'dynamic'.")
        if self.video_frame_count_multiple is not None:
            if (
                self.video_frame_count_multiple < self.temporal_patch_size
                or self.video_frame_count_multiple % self.temporal_patch_size != 0
            ):
                raise ValueError(
                    "video_frame_count_multiple must be >= temporal_patch_size and "
                    "divisible by it."
                )
            if self.video_min_num_frames < self.video_frame_count_multiple:
                raise ValueError(
                    "video_min_num_frames must be at least video_frame_count_multiple."
                )
            if self.video_max_num_frames % self.video_frame_count_multiple != 0:
                raise ValueError(
                    "video_max_num_frames must be divisible by "
                    "video_frame_count_multiple."
                )
        return self

    media_preprocessing_num_threads: Annotated[int, Field(ge=1)] | None = Field(
        default=None,
        description="Torch CPU threads in SFT v2 MIMO encoder loader workers only; None preserves the worker setting. No effect with num_workers=0.",
    )


class _EnergonComponentConfig(BaseModel, extra="allow"):
    """Shared selection fields for built-in and file-backed Energon plugins."""

    _label: ClassVar[str]
    name: str | None
    python_file: str | None = None
    object_name: str | None = None
    options: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _from_registry_key(cls, value: Any) -> Any:
        if isinstance(value, str):
            return {"name": value}
        if isinstance(value, dict) and "object" in value:
            raise ValueError("object is not supported; use object_name.")
        if isinstance(value, dict) and value.get("python_file") and "name" not in value:
            return {**value, "name": None}
        return value

    @model_validator(mode="after")
    def _validate_component_reference(self) -> Self:
        if self.name is not None:
            if self.python_file is not None or self.object_name is not None:
                raise ValueError(
                    f"{self._label} must use either name or python_file and object_name."
                )
            return self
        if not self.python_file or not self.object_name:
            raise ValueError(
                f"File-backed {self._label.lower()}s require python_file and object_name."
            )
        return self


class EnergonTaskEncoderConfig(_EnergonComponentConfig):
    """One built-in or file-backed task encoder and optional packing."""

    _label: ClassVar[str] = "Task encoder"
    name: str | None = "generic_sft"
    packing: EnergonPackingConfig | None = None


class EnergonCookerConfig(_EnergonComponentConfig):
    """One built-in or file-backed source cooker."""

    _label: ClassVar[str] = "Cooker"
    name: str | None = "generic_conversation"
    has_subflavors: dict[str, str | int | float | bool | None] | None = None


class EnergonConstructionSnapshotConfig(BaseModel, extra="forbid"):
    """Opt-in SFTv2 construction sharing; provided snapshots override capture."""

    mode: Literal["off", "auto", "provided"] = "auto"
    path: str | None = None
    sha256: str | None = None
    recipe_identity: str | None = None
    timeout_seconds: Annotated[float, Field(gt=0)] = 600.0

    @model_validator(mode="after")
    def _validate_snapshot(self) -> Self:
        supplied = self.path is not None or self.sha256 is not None
        if self.mode == "provided":
            if not self.path or not self.sha256:
                raise ValueError(
                    "Provided construction snapshots require path and sha256."
                )
            if len(self.sha256) != 64 or any(
                c not in "0123456789abcdef" for c in self.sha256
            ):
                raise ValueError(
                    "Construction snapshot sha256 must be 64 lowercase hex characters."
                )
        elif supplied:
            raise ValueError("Construction snapshot path/sha256 require mode=provided.")
        if self.recipe_identity is not None and not self.recipe_identity:
            raise ValueError("Construction snapshot recipe_identity cannot be empty.")
        return self


class EnergonLoaderConfig(BaseModel, extra="allow"):
    """Shared Energon settings for driver- and worker-owned SFT loaders."""

    model_family: ModelFamily = Field(
        description="Model family used to validate cooker and task-encoder support."
    )
    construction_snapshot: EnergonConstructionSnapshotConfig | None = None
    num_workers: Annotated[int, Field(ge=0)] = 8
    shuffle_buffer_size: Annotated[int, Field(ge=0)] = 1000
    max_samples_per_sequence: (
        Annotated[
            int,
            Field(
                ge=1,
                description="Maximum sequential sample run used when sharding a dataset.",
            ),
        ]
        | None
    ) = None
    # Packing is configured by task_encoder.packing. Keep the old field in the
    # resolved config so older recipes that set it to null remain loadable.
    packing_buffer_size: None = None
    batch_grouping: Literal["auto"] = "auto"
    processor_adapter: Literal["hf_multimodal"] = "hf_multimodal"
    topology_mapper: Literal["default"] = "default"
    task_encoder: EnergonTaskEncoderConfig = Field(
        default_factory=EnergonTaskEncoderConfig
    )
    cookers: list[EnergonCookerConfig] = Field(
        default_factory=lambda: [EnergonCookerConfig()]
    )
    seed_offset: int = 0
    prefetch_factor: Annotated[int, Field(ge=1)] = 2
    checkpoint_every_sec: Annotated[float, Field(gt=0)] = 60.0
    watchdog_timeout_seconds: Annotated[float, Field(gt=0)] | None = 60.0
    nvdataset_cache_dir: str | None = Field(
        default=None,
        description=(
            "Root used to resolve dss:// dataset paths. When set, this is "
            "exported as NVDATASET_CACHE_DIR for Energon loader workers."
        ),
    )
    cache_pool_max_gbytes: Annotated[float, Field(gt=0)] | None = Field(
        default=None,
        description="Maximum file-store cache size in GiB; None uses Energon's limit.",
    )
    cache_pool_num_workers: Annotated[int, Field(ge=1)] | None = Field(
        default=None,
        description="FileStoreCachePool copy threads; None uses Energon's default.",
    )
    gc_collect_every_n_steps: Annotated[int, Field(ge=0)] | None = Field(
        default=None,
        description=(
            "Loader steps between forced garbage collections; 0 disables, "
            "None uses Energon's default."
        ),
    )
