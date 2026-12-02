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

# ruff: noqa: E402

import random
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from pydantic import ValidationError

pytest.importorskip("megatron.energon")

from megatron.energon.errors import ErrorContext, FatalSampleError

from nemo_rl.data.energon.config import (
    EnergonLoaderConfig,
    EnergonTaskEncoderConfig,
    EnergonTaskEncoderOptions,
)
from nemo_rl.data.energon.multimodal.task_encoders.generic_sft import (
    HFMultimodalSFTProcessorAdapter,
)
from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_multimodal import (
    Nemotron4MultiModalTaskEncoder,
)
from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_visual import (
    _NemotronVisualProcessorAdapter,
    _VideoSelection,
)
from nemo_rl.data.energon.multimodal.types import CanonicalSFTSample, MediaRef
from nemo_rl.data.energon.sft_dataloader import _identity_loader_config

pytestmark = [pytest.mark.mcore, pytest.mark.usefixtures("energon_worker_context")]


@pytest.fixture
def adapter() -> _NemotronVisualProcessorAdapter:
    processor = SimpleNamespace(
        image_token_id=18,
        tokenizer=SimpleNamespace(convert_tokens_to_ids=lambda token: 18),
        apply_chat_template=lambda *args, **kwargs: "",
        image_processor=SimpleNamespace(
            min_num_patches=1,
            max_num_patches=12_100,
            _downsample_factor=2,
            patch_size=14,
            video_target_num_patches=1_024,
        ),
    )
    return _NemotronVisualProcessorAdapter(
        processor=processor,
        max_sequence_length=524_288,
        patch_dim=14,
        temporal_patch_size=1,
    )


@pytest.mark.parametrize("num_tokens_available", [-1, 0, 1, 16])
@pytest.mark.parametrize("num_images", [1, 3])
@pytest.mark.parametrize(
    "width,height", [(448, 224), (1, 1), (14_000, 14), (14, 14_000)]
)
def test_image_grids_remain_valid_with_small_budgets(
    adapter: _NemotronVisualProcessorAdapter,
    num_tokens_available: int,
    num_images: int,
    width: int,
    height: int,
) -> None:
    occurrences = [
        (
            index,
            MediaRef(
                modality="image",
                value=f"image-{index}",
                metadata=(("width", width), ("height", height)),
            ),
        )
        for index in range(num_images)
    ]
    plans = adapter._plan_visual_occurrences(
        occurrences,
        video_selections={},
        num_tokens_available=num_tokens_available,
        data_augment=False,
    )

    assert len(plans) == num_images
    for plan in plans:
        grid_width, grid_height = plan.patch_sizes[0]
        assert grid_width >= 2 and grid_height >= 2
        assert grid_width % 2 == 0 and grid_height % 2 == 0
        assert plan.num_embeddings == (grid_width // 2) * (grid_height // 2)
        assert plan.num_embeddings >= 1


def test_normal_image_budget_keeps_expected_grid(
    adapter: _NemotronVisualProcessorAdapter,
) -> None:
    plans = adapter._plan_visual_occurrences(
        [(0, MediaRef("image", "image", (("width", 448), ("height", 224))))],
        video_selections={},
        num_tokens_available=16,
        data_augment=False,
    )

    assert plans[0].patch_sizes == ((12, 4),)
    assert plans[0].num_embeddings == 12


@pytest.mark.parametrize("num_tokens_available", [64, 300, 2_000])
def test_image_budget_counts_row_break_tokens(
    adapter: _NemotronVisualProcessorAdapter, num_tokens_available: int
) -> None:
    """Tall images add one <image_break> per row; the fit must leave room for them."""
    adapter._image_break_token_id = 19
    occurrences = [
        (index, MediaRef("image", f"page-{index}", (("width", 448), ("height", 4_480))))
        for index in range(3)
    ]
    plans = adapter._plan_visual_occurrences(
        occurrences,
        video_selections={},
        num_tokens_available=num_tokens_available,
        data_augment=False,
    )

    assert all(plan.row_widths for plan in plans)
    assert sum(plan.num_visual_tokens for plan in plans) <= num_tokens_available


@pytest.mark.parametrize("num_tokens_available", [1_500, 3_000, 6_000])
@pytest.mark.parametrize("temporal_patch_size", [1, 2])
def test_mixed_image_video_budget_counts_video_row_breaks(
    adapter: _NemotronVisualProcessorAdapter,
    num_tokens_available: int,
    temporal_patch_size: int,
) -> None:
    """Video tubelets also get <image_break> rows; images shrink to make room."""
    adapter._image_break_token_id = 19
    adapter.temporal_patch_size = temporal_patch_size
    occurrences = [
        (0, MediaRef("image", "page-0", (("width", 448), ("height", 4_480)))),
        (
            0,
            MediaRef("video", "clip", (("video_width", 640), ("video_height", 480))),
        ),
        (1, MediaRef("image", "page-1", (("width", 448), ("height", 4_480)))),
    ]
    plans = adapter._plan_visual_occurrences(
        occurrences,
        video_selections={
            1: _VideoSelection(timestamps=(0.0, 0.5, 1.0, 1.5), aug_scale_frames_up=1.0)
        },
        num_tokens_available=num_tokens_available,
        data_augment=False,
    )

    video = plans[1]
    assert video.modality == "video"
    assert len(video.embedding_widths) == 4 // temporal_patch_size
    assert video.row_widths and all(
        width // row_width > 1
        for width, row_width in zip(video.embedding_widths, video.row_widths)
    )
    assert sum(plan.num_visual_tokens for plan in plans) <= num_tokens_available


def test_nm4_sample_errors_are_skipped_without_consecutive_limit() -> None:
    logged_errors: list[Exception] = []

    def log_error(exception: Exception, sample: object, sources: object) -> None:
        logged_errors.append(exception)

    context = ErrorContext(
        name="nm4.cook",
        handler=log_error,
        tolerance=Nemotron4MultiModalTaskEncoder.__default_failure_tolerance__,
    )
    for _ in range(101):
        with context.handle_errors({"__key__": "empty-conversation"}):
            raise ValueError(
                "Nemotron fragment conversations require a non-empty list."
            )
    assert len(logged_errors) == 101
    with context.handle_errors({"__key__": "valid"}):
        pass


def test_nm4_system_errors_remain_fatal() -> None:
    def log_error(exception: Exception, sample: object, sources: object) -> None:
        pytest.fail("System errors must bypass the sample-error handler.")

    context = ErrorContext(
        name="nm4.cook",
        handler=log_error,
        tolerance=Nemotron4MultiModalTaskEncoder.__default_failure_tolerance__,
    )
    with pytest.raises(FatalSampleError, match="system exception"):
        with context.handle_errors({"__key__": "sample"}):
            raise ImportError("Missing runtime dependency")


def _make_visual_adapter(
    *,
    temporal_patch_size: int = 2,
    video_min_num_frames: int = 8,
    video_max_num_frames: int = 64,
    video_default_fps: int = 2,
    video_frame_count_multiple: int | None = None,
    video_frame_temporal_jitter: bool = False,
    video_aug_scale_frames_up: int | None = None,
    video_aug_scale_resolution_up: int | None = None,
    video_aug_scale_resolution_only: bool = False,
    video_maintain_aspect_ratio: bool = False,
) -> _NemotronVisualProcessorAdapter:
    processor = SimpleNamespace(
        image_token_id=18,
        tokenizer=SimpleNamespace(convert_tokens_to_ids=lambda token: 18),
        apply_chat_template=lambda *args, **kwargs: "",
        image_processor=SimpleNamespace(
            min_num_patches=1,
            max_num_patches=12_100,
            _downsample_factor=2,
            patch_size=14,
            video_target_num_patches=1_024,
            video_maintain_aspect_ratio=video_maintain_aspect_ratio,
        ),
    )
    return _NemotronVisualProcessorAdapter(
        processor=processor,
        max_sequence_length=524_288,
        patch_dim=14,
        temporal_patch_size=temporal_patch_size,
        video_min_num_frames=video_min_num_frames,
        video_max_num_frames=video_max_num_frames,
        video_default_fps=video_default_fps,
        video_frame_count_multiple=video_frame_count_multiple,
        video_frame_temporal_jitter=video_frame_temporal_jitter,
        video_aug_scale_frames_up=video_aug_scale_frames_up,
        video_aug_scale_resolution_up=video_aug_scale_resolution_up,
        video_aug_scale_resolution_only=video_aug_scale_resolution_only,
    )


def _video_ref(
    *,
    duration: float,
    num_frames: int,
    width: int = 1920,
    height: int = 1080,
    start_time: float | None = None,
    end_time: float | None = None,
) -> MediaRef:
    metadata: list[tuple[str, object]] = [
        ("video_duration", duration),
        ("video_num_frames", num_frames),
        ("video_width", width),
        ("video_height", height),
    ]
    if start_time is not None:
        metadata.append(("start_time", start_time))
    if end_time is not None:
        metadata.append(("end_time", end_time))
    return MediaRef("video", "clip.mp4", tuple(metadata))


@pytest.mark.parametrize("video_maintain_aspect_ratio", [False, True])
@pytest.mark.parametrize("video_aug_scale_resolution_only", [True, False])
def test_video_data_augment_false_disables_scale_augmentation_and_preserves_resolution(
    monkeypatch: pytest.MonkeyPatch,
    video_maintain_aspect_ratio: bool,
    video_aug_scale_resolution_only: bool,
) -> None:
    """Explicit data_augment=False must bypass video_aug_scale_* downscaling."""
    adapter = _make_visual_adapter(
        temporal_patch_size=2,
        video_min_num_frames=8,
        video_max_num_frames=64,
        video_default_fps=2,
        video_aug_scale_frames_up=4,
        video_aug_scale_resolution_up=2,
        video_aug_scale_resolution_only=video_aug_scale_resolution_only,
        video_maintain_aspect_ratio=video_maintain_aspect_ratio,
    )
    monkeypatch.setattr(random, "choice", lambda values: max(values))
    ref = _video_ref(duration=10.0, num_frames=300, width=1920, height=1080)

    def _plan_for(
        subflavors: dict[str, Any],
    ) -> tuple[_VideoSelection, tuple[int, int]]:
        sample = CanonicalSFTSample(
            __key__="clip",
            __restore_key__=(),
            __subflavors__=subflavors,
            messages=(),
            tools=None,
            media=(ref,),
        )
        selections = adapter._video_selections(sample)
        (plan,) = adapter._plan_visual_occurrences(
            [(0, ref)],
            video_selections=selections,
            num_tokens_available=524_288,
            data_augment=bool(subflavors.get("data_augment", False)),
        )
        return selections[0], plan.patch_sizes[0]

    no_aug_selection, no_aug_grid = _plan_for({"data_augment": False})
    assert no_aug_selection.aug_scale_frames_up == 1.0
    assert len(no_aug_selection.timestamps) == 20
    # Full 1024-patch budget preserved (32x32 square or ~16:9 42x24), not 16x16.
    assert no_aug_grid[0] * no_aug_grid[1] >= 1_000

    # Legacy blends that omit data_augment or set it True retain augmentation.
    for subflavors in ({}, {"data_augment": True}):
        aug_selection, aug_grid = _plan_for(subflavors)
        assert aug_selection.aug_scale_frames_up == 4.0
        assert aug_grid[0] * aug_grid[1] <= 256


@pytest.mark.parametrize(
    ("num_source_frames", "duration", "expected_frames"),
    [
        (10, 10.0, 10),  # 1 fps clip with 4x aug: 80 -> capped at 10
        (9, 9.0, 8),  # odd source frame cap rounds down to multiple of T=2
        (20, 10.0, 20),  # 2 fps clip with 4x aug: 80 -> capped at 20
        (300, 10.0, 80),  # 30 fps clip has enough source frames for 4x aug
    ],
)
def test_video_frame_selection_caps_oversampling_at_num_source_frames(
    monkeypatch: pytest.MonkeyPatch,
    num_source_frames: int,
    duration: float,
    expected_frames: int,
) -> None:
    """Scaled fps sampling must never exceed num_source_frames when >= min_frames."""
    adapter = _make_visual_adapter(
        temporal_patch_size=2,
        video_min_num_frames=8,
        video_max_num_frames=64,
        video_default_fps=2,
        video_aug_scale_frames_up=4,
        video_aug_scale_resolution_only=False,
    )
    monkeypatch.setattr(random, "choice", lambda values: 4.0)
    ref = _video_ref(duration=duration, num_frames=num_source_frames)
    selection = adapter._select_video_frames(ref)

    assert len(selection.timestamps) == expected_frames
    assert len(selection.timestamps) <= num_source_frames


@pytest.mark.parametrize(
    ("duration", "num_source_frames"),
    [
        (1.0 / 30.0, 1),
        (0.2, 6),
        (0.5, 15),
        (0.99, 30),
        (1.0, 30),
        (1.5, 45),
        (4.5, 135),
        (10.0, 300),
        (300.0, 9000),
    ],
)
def test_non_jitter_timestamps_clamp_short_clips_bit_for_bit(
    duration: float, num_source_frames: int
) -> None:
    """Non-jitter timestamps clamp <1s clips to 0.0 and match >=1s bit-for-bit."""
    adapter = _make_visual_adapter(
        temporal_patch_size=2,
        video_min_num_frames=8,
        video_max_num_frames=64,
        video_default_fps=2,
        video_frame_temporal_jitter=False,
    )
    ref = _video_ref(duration=duration, num_frames=num_source_frames)
    selection = adapter._select_video_frames(ref)
    count = len(selection.timestamps)

    segment_size = float(duration - 1) / count
    expected = (segment_size * (torch.arange(count, dtype=torch.float32) + 0.5)).clamp(
        min=0.0
    )
    assert selection.timestamps == tuple(float(v) for v in expected.tolist())
    assert all(0.0 <= ts <= duration for ts in selection.timestamps)
    if duration < 1.0:
        assert all(ts == 0.0 for ts in selection.timestamps)


def test_sub_second_clipped_segment_clamps_before_adding_clip_start() -> None:
    """A <1s sub-clip must clamp at 0 before offsetting by start_time."""
    adapter = _make_visual_adapter(
        temporal_patch_size=2,
        video_frame_temporal_jitter=False,
    )
    ref = _video_ref(
        duration=20.0,
        num_frames=600,
        start_time=5.0,
        end_time=5.4,
    )
    selection = adapter._select_video_frames(ref)
    assert all(ts == 5.0 for ts in selection.timestamps)

    jitter_adapter = _make_visual_adapter(
        temporal_patch_size=2,
        video_frame_temporal_jitter=True,
    )
    jitter_selection = jitter_adapter._select_video_frames(ref)
    assert all(5.0 <= ts <= 5.4 for ts in jitter_selection.timestamps)


@pytest.mark.parametrize(
    ("num_source_frames", "fps", "max_frames", "expected_multiple_2"),
    [
        (1, 30.0, 64, 2),
        (3, 30.0, 64, 2),
        (7, 30.0, 64, 6),
        (90, 30.0, 64, 8),
        (135, 30.0, 64, 10),
        (17, 2.0, 64, 16),
        (300, 29.97, 64, 20),
        (9000, 30.0, 128, 128),
    ],
)
def test_video_frame_count_multiple_enforces_even_frames_for_t1(
    num_source_frames: int,
    fps: float,
    max_frames: int,
    expected_multiple_2: int,
) -> None:
    """Explicit video_frame_count_multiple=2 preserves even frame counts at T=1."""
    adapter = _make_visual_adapter(
        temporal_patch_size=1,
        video_min_num_frames=8,
        video_max_num_frames=max_frames,
        video_default_fps=2,
        video_frame_count_multiple=2,
    )
    ref = _video_ref(duration=num_source_frames / fps, num_frames=num_source_frames)
    selection = adapter._select_video_frames(ref)

    assert len(selection.timestamps) == expected_multiple_2
    assert len(selection.timestamps) % 2 == 0

    # Tubelet grouping remains T=1 (one embedding grid per sampled frame).
    (plan,) = adapter._plan_visual_occurrences(
        [(0, ref)],
        video_selections={0: selection},
        num_tokens_available=524_288,
        data_augment=False,
    )
    assert len(plan.embedding_widths) == expected_multiple_2


def test_video_frame_count_multiple_default_falls_back_to_temporal_patch_size() -> None:
    """Omitting video_frame_count_multiple keeps legacy T=1 and T=2 behavior."""
    t1_default = _make_visual_adapter(
        temporal_patch_size=1,
        video_min_num_frames=8,
        video_max_num_frames=64,
    )
    t1_even = _make_visual_adapter(
        temporal_patch_size=1,
        video_min_num_frames=8,
        video_max_num_frames=64,
        video_frame_count_multiple=2,
    )
    t2_default = _make_visual_adapter(
        temporal_patch_size=2,
        video_min_num_frames=8,
        video_max_num_frames=64,
    )
    t2_explicit = _make_visual_adapter(
        temporal_patch_size=2,
        video_min_num_frames=8,
        video_max_num_frames=64,
        video_frame_count_multiple=2,
    )

    assert t1_default.video_frame_count_multiple == 1
    assert t2_default.video_frame_count_multiple == 2
    assert t2_default.fingerprint == t2_explicit.fingerprint
    assert t1_default.fingerprint != t1_even.fingerprint

    odd_ref = _video_ref(duration=3.5, num_frames=7)
    assert len(t1_default._select_video_frames(odd_ref).timestamps) == 7
    assert len(t1_even._select_video_frames(odd_ref).timestamps) == 6
    assert len(t2_default._select_video_frames(odd_ref).timestamps) == 6


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            {"temporal_patch_size": 1, "video_frame_count_multiple": 0},
            "video_frame_count_multiple",
        ),
        (
            {"temporal_patch_size": 1, "video_frame_count_multiple": -2},
            "video_frame_count_multiple",
        ),
        (
            {"temporal_patch_size": 1, "video_frame_count_multiple": True},
            "video_frame_count_multiple",
        ),
        (
            {"temporal_patch_size": 2, "video_frame_count_multiple": 1},
            "video_frame_count_multiple",
        ),
        (
            {"temporal_patch_size": 2, "video_frame_count_multiple": 3},
            "video_frame_count_multiple",
        ),
        (
            {
                "temporal_patch_size": 1,
                "video_min_num_frames": 1,
                "video_max_num_frames": 64,
                "video_frame_count_multiple": 2,
            },
            "video_min_num_frames",
        ),
        (
            {
                "temporal_patch_size": 1,
                "video_min_num_frames": 8,
                "video_max_num_frames": 63,
                "video_frame_count_multiple": 2,
            },
            "video_max_num_frames",
        ),
    ],
)
def test_video_frame_count_multiple_validation_rejects_invalid_values(
    kwargs: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _make_visual_adapter(**kwargs)


def test_energon_options_and_loader_identity_for_video_frame_count_multiple() -> None:
    """Pydantic options validate video_frame_count_multiple and preserve legacy identity."""
    opts = EnergonTaskEncoderOptions(
        temporal_patch_size=1,
        video_min_num_frames=8,
        video_max_num_frames=128,
        video_frame_count_multiple=2,
    )
    assert opts.video_frame_count_multiple == 2

    with pytest.raises(ValidationError):
        EnergonTaskEncoderOptions(temporal_patch_size=2, video_frame_count_multiple=3)
    with pytest.raises(ValidationError):
        EnergonTaskEncoderOptions(
            temporal_patch_size=1,
            video_max_num_frames=63,
            video_frame_count_multiple=2,
        )

    def _loader(options: dict[str, Any]) -> EnergonLoaderConfig:
        return EnergonLoaderConfig(
            model_family="nemotron",
            task_encoder=EnergonTaskEncoderConfig(
                name="nemotron4_multimodal", options=options
            ),
        )

    base: dict[str, Any] = {"prompt_format": "nemotron6-moe"}
    assert _identity_loader_config(_loader(base)) == _identity_loader_config(
        _loader({**base, "video_frame_count_multiple": None})
    )
    assert _identity_loader_config(_loader(base)) != _identity_loader_config(
        _loader({**base, "video_frame_count_multiple": 2})
    )


def test_task_encoder_forwards_video_frame_count_multiple() -> None:
    """Nemotron4MultiModalTaskEncoder forwards video_frame_count_multiple to its adapter."""
    processor = SimpleNamespace(
        image_token_id=18,
        tokenizer=SimpleNamespace(
            pad_token_id=0, convert_tokens_to_ids=lambda token: 18
        ),
        apply_chat_template=lambda *args, **kwargs: "",
    )
    base_adapter = HFMultimodalSFTProcessorAdapter(
        processor=processor,
        max_sequence_length=128,
        add_bos=False,
        add_eos=False,
        add_generation_prompt=False,
    )
    encoder = Nemotron4MultiModalTaskEncoder(
        adapter=base_adapter,
        cooker_functions=[],
        include_source_ids=True,
        tokenizer=processor.tokenizer,
        patch_dim=14,
        temporal_patch_size=1,
        video_min_num_frames=8,
        video_max_num_frames=64,
        video_frame_count_multiple=2,
    )
    assert encoder._multimodal_adapter.video_frame_count_multiple == 2
    selection = encoder._multimodal_adapter._select_video_frames(
        _video_ref(duration=1.0 / 30.0, num_frames=1)
    )
    assert selection.timestamps == (0.0, 0.0)
