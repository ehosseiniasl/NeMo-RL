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

"""Exercise native owned-frame processing against the full reference path."""

# ruff: noqa: E402

from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip("megatron.energon")
pytestmark = pytest.mark.mcore

import torch
from PIL import Image
from transformers.models.pixtral.image_processing_pil_pixtral import (
    PixtralImageProcessorPil,
)
from transformers.models.pixtral.processing_pixtral import PixtralProcessor

from nemo_rl.data.energon.multimodal.task_encoders import nemotron4_visual as visual
from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_visual import (
    NemotronVisualPlan,
    _NemotronVisualProcessorAdapter,
)
from nemo_rl.data.energon.multimodal.types import MediaRef
from nemo_rl.data.multimodal_utils import MIMO_MEDIA_OUTPUT_COUNTS_KEY
from tests.unit.data.test_nm4_hf_processor_geometry import processor  # noqa: F401


@pytest.fixture
def adapter(processor: PixtralProcessor):  # noqa: F811 - imported pytest fixture
    return _NemotronVisualProcessorAdapter(
        processor=processor,
        max_sequence_length=4096,
        patch_dim=14,
        temporal_patch_size=1,
        prompt_format="processor_chat_template",
        visual_geometry="hf",
        mimo_role="encoder",
    )


def assert_selected(actual, reference, owned):
    for key in ("pixel_values", "imgs_sizes", MIMO_MEDIA_OUTPUT_COUNTS_KEY):
        a = actual[key].tensors[0]
        b = reference[key].tensors[0]
        assert torch.equal(a, b[owned]), key
        assert a.dtype == b.dtype
    assert actual["num_frames"].tensors[0].tolist() == [len(owned)]


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32])
@pytest.mark.parametrize("owned", [[0, 2], [1, 3], [0, 1, 2, 3]])
def test_native_pixels_match_full_processing(adapter, dtype, owned):
    frames = (
        torch.arange(4 * 3 * 28 * 28).reshape(4, 3, 28, 28).remainder(256).to(dtype)
    )
    if dtype == torch.float32:
        frames = frames / 255
    before = frames.clone()
    ref = MediaRef("video", frames, (("video_fps", 2.0),))
    plan = NemotronVisualPlan(
        0, 0, "video", ((2, 2),) * 4, (1,) * 4, tuple(i / 2 for i in range(4))
    )
    sample = SimpleNamespace(__key__="video")
    reference, _ = adapter._process_media(ref, plan, sample)
    method = type(adapter)._process_owned_frames
    with patch.object(
        adapter.processor, "_process_images", wraps=adapter.processor._process_images
    ) as process:
        actual, decoded = adapter._process_owned_frames(ref, plan, sample, owned)
    assert decoded
    assert_selected(actual, reference, owned)
    assert torch.equal(frames, before)
    assert type(adapter)._process_owned_frames is method
    assert process.call_count == len(owned)


def test_native_image_and_empty_ownership(adapter):
    ref = MediaRef("image", Image.new("RGBA", (28, 28), (19, 67, 111, 128)))
    plan = NemotronVisualPlan(0, 0, "image", ((2, 2),), (1,))
    sample = SimpleNamespace(__key__="image")
    reference, _ = adapter._process_media(ref, plan, sample)
    actual, decoded = adapter._process_owned_frames(ref, plan, sample, [0])
    assert decoded
    assert_selected(actual, reference, [0])
    with patch.object(
        adapter, "_process_media", side_effect=AssertionError("must not read")
    ):
        assert adapter._process_owned_frames(ref, plan, sample, []) == ({}, True)


def test_failed_decode_retains_black_frames_and_mask(adapter, caplog):
    ref = MediaRef("video", b"not a video")
    plan = NemotronVisualPlan(
        0, 0, "video", ((2, 2),) * 4, (1,) * 4, tuple(i / 2 for i in range(4))
    )
    sample = SimpleNamespace(__key__="bad", __sources__=())
    with patch.object(visual, "AVDecoder", wraps=visual.AVDecoder) as decoder:
        actual, decoded = adapter._process_owned_frames(ref, plan, sample, [1, 3])
    assert decoder.call_count == 1
    assert not decoded
    assert actual["pixel_values"].tensors[0].shape == (2, 3, 28, 28)
    assert actual["num_frames"].tensors[0].tolist() == [2]
    assert (
        len(
            [
                record
                for record in caplog.records
                if "failed to decode" in record.message
            ]
        )
        == 1
    )


def test_worker_thread_option_is_explicit_and_applied_once(adapter):
    ref = MediaRef("image", Image.new("RGB", (28, 28)))
    plan = NemotronVisualPlan(0, 0, "image", ((2, 2),), (1,))
    sample = SimpleNamespace(__key__="thread-setting")
    adapter.media_preprocessing_num_threads = 4
    with (
        patch("torch.utils.data.get_worker_info", return_value=object()),
        patch("torch.set_num_threads") as set_threads,
    ):
        adapter._process_owned_frames(ref, plan, sample, [0])
        adapter._process_owned_frames(ref, plan, sample, [0])
    set_threads.assert_called_once_with(4)


def test_frame_selection_keeps_full_decode_schedule(adapter):
    frames = torch.arange(4 * 3 * 28 * 28).reshape(4, 3, 28, 28).to(torch.uint8)
    calls = []

    def get_clips(*, video_clip_ranges, video_unit):
        calls.append((video_clip_ranges, video_unit))
        return SimpleNamespace(video_clips=[frame[None] for frame in frames])

    adapter.video_decode_thread_count = 0
    ref = MediaRef("video", SimpleNamespace(get_clips=get_clips))
    plan = NemotronVisualPlan(
        0, 0, "video", ((2, 2),) * 4, (1,) * 4, (0.0, 0.5, 1.0, 1.5)
    )
    _, decoded = adapter._process_owned_frames(
        ref, plan, SimpleNamespace(__key__="decode-schedule"), [1, 3]
    )
    assert decoded
    assert calls == [([(t, t) for t in plan.frame_timestamps], "seconds")]


def test_dynamic_geometry_keeps_original_transform(adapter):
    adapter.visual_geometry = "dynamic"
    ref = MediaRef("image", Image.new("RGBA", (56, 28), (19, 67, 111, 128)))
    plan = NemotronVisualPlan(0, 0, "image", ((2, 2),), (1,))
    sample = SimpleNamespace(__key__="dynamic")
    expected, _ = adapter._process_media(ref, plan, sample)
    with patch.object(
        adapter, "_process_media", wraps=adapter._process_media
    ) as process:
        actual, decoded = adapter._process_owned_frames(ref, plan, sample, [0])
    assert decoded
    assert_selected(actual, expected, [0])
    process.assert_called_once_with(ref, plan, sample, owned_frames=[0])


@pytest.mark.parametrize("owned", [[3, 1], [1, 1], [0, 3]])
def test_invalid_tubelet_ownership_is_rejected(adapter, owned):
    adapter.temporal_patch_size = 2
    ref = MediaRef(
        "video", torch.zeros(4, 3, 28, 28, dtype=torch.uint8), (("video_fps", 2.0),)
    )
    plan = NemotronVisualPlan(
        0, 0, "video", ((2, 2),) * 4, (1, 1), (0.0, 0.5, 1.0, 1.5)
    )
    with pytest.raises(ValueError, match="not sorted whole units"):
        adapter._process_owned_frames(
            ref, plan, SimpleNamespace(__key__="invalid"), owned
        )


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32])
@pytest.mark.parametrize("owned", [[0, 1], [2, 3], [0, 1, 2, 3]])
def test_owned_tubelets_preserve_pixels_and_output_counts(adapter, dtype, owned):
    adapter.temporal_patch_size = 2
    frames = (
        torch.arange(4 * 3 * 28 * 28).reshape(4, 3, 28, 28).remainder(256).to(dtype)
    )
    if dtype == torch.float32:
        frames /= 255
    ref = MediaRef("video", frames, (("video_fps", 2.0),))
    plan = NemotronVisualPlan(
        0, 0, "video", ((2, 2),) * 4, (1, 1), (0.0, 0.5, 1.0, 1.5)
    )
    sample = SimpleNamespace(__key__="tubelets")
    reference, _ = adapter._process_media(ref, plan, sample)
    actual, decoded = adapter._process_owned_frames(ref, plan, sample, owned)
    assert decoded
    for key in ("pixel_values", "imgs_sizes"):
        assert torch.equal(actual[key].tensors[0], reference[key].tensors[0][owned])
    units = [index // 2 for index in owned[::2]]
    assert torch.equal(
        actual[MIMO_MEDIA_OUTPUT_COUNTS_KEY].tensors[0],
        reference[MIMO_MEDIA_OUTPUT_COUNTS_KEY].tensors[0][units],
    )
    assert actual["num_frames"].tensors[0].tolist() == [len(owned)]


@pytest.mark.parametrize("backend", ["torchvision", "pil"])
@pytest.mark.parametrize("height, width", [(60, 90), (500, 700), (37, 451)])
def test_native_pixels_match_full_processing_after_resize(
    adapter, height, width, backend
) -> None:
    if backend == "pil":
        adapter.processor.image_processor = PixtralImageProcessorPil(
            size={"longest_edge": 448}, patch_size={"height": 14, "width": 14}
        )
    frames = torch.randint(
        0,
        256,
        (4, 3, height, width),
        dtype=torch.uint8,
        generator=torch.Generator().manual_seed(0),
    )
    output, _ = adapter.processor._process_images(
        images=[frames[0]], return_tensors="pt"
    )
    out_h, out_w = output["pixel_values"][0].shape[-2:]
    assert (out_h, out_w) != (height, width)
    plan = NemotronVisualPlan(
        0, 0, "video", ((out_w // 14, out_h // 14),) * 4, (1,) * 4, (0.0, 0.5, 1.0, 1.5)
    )
    ref = MediaRef("video", frames, (("video_fps", 2.0),))
    sample = SimpleNamespace(__key__="resize")
    reference, _ = adapter._process_media(ref, plan, sample)
    with patch.object(
        adapter.processor, "_process_images", wraps=adapter.processor._process_images
    ) as process:
        actual, decoded = adapter._process_owned_frames(ref, plan, sample, [1, 3])
    assert decoded
    assert process.call_count == 2
    assert_selected(actual, reference, [1, 3])


@pytest.mark.parametrize("setting", [None, 4])
def test_main_process_thread_setting_is_unchanged(adapter, setting) -> None:
    adapter.media_preprocessing_num_threads = setting
    with (
        patch("torch.utils.data.get_worker_info", return_value=None),
        patch("torch.set_num_threads") as set_threads,
    ):
        adapter._process_owned_frames(
            MediaRef("image", Image.new("RGB", (28, 28))),
            NemotronVisualPlan(0, 0, "image", ((2, 2),), (1,)),
            SimpleNamespace(__key__="main-process"),
            [0],
        )
    set_threads.assert_not_called()


@pytest.mark.parametrize("prompt", ["processor_chat_template", "nemotron6-moe"])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32])
def test_dynamic_video_preprocesses_only_owned_frames(adapter, prompt, dtype) -> None:
    adapter.visual_geometry = "dynamic"
    adapter.prompt_format = prompt
    frames = torch.randint(
        0,
        256,
        (4, 3, 60, 90),
        dtype=torch.uint8,
        generator=torch.Generator().manual_seed(0),
    ).to(dtype)
    if dtype == torch.float32:
        frames /= 255
    ref = MediaRef("video", frames, (("video_fps", 2.0),))
    plan = NemotronVisualPlan(
        0, 0, "video", ((4, 2),) * 4, (1,) * 4, (0.0, 0.5, 1.0, 1.5)
    )
    sample = SimpleNamespace(__key__="dynamic-video")
    reference, _ = adapter._process_media(ref, plan, sample)
    with patch.object(visual, "_TO_PIL_IMAGE", wraps=visual._TO_PIL_IMAGE) as convert:
        actual, decoded = adapter._process_owned_frames(ref, plan, sample, [1, 3])
    assert decoded
    assert convert.call_count == 2
    assert_selected(actual, reference, [1, 3])


def test_full_frame_count_is_checked_before_selection(adapter, caplog) -> None:
    ref = MediaRef(
        "video", torch.zeros(4, 3, 28, 28, dtype=torch.uint8), (("video_fps", 2.0),)
    )
    plan = NemotronVisualPlan(0, 0, "video", ((2, 2),) * 4, (1,) * 4, (0.0, 0.5))
    actual, decoded = adapter._process_owned_frames(
        ref, plan, SimpleNamespace(__key__="short-plan", __sources__=()), [0]
    )
    assert not decoded
    assert actual["pixel_values"].tensors[0].shape[0] == 1
    assert "plan has 4 frames but decoding produced 2" in caplog.text


@pytest.mark.parametrize("owned", [[-1], [4]])
def test_out_of_range_ownership_fails_before_decode(adapter, owned) -> None:
    with patch.object(adapter, "_process_media") as process:
        with pytest.raises(ValueError, match="not sorted whole units"):
            adapter._process_owned_frames(
                MediaRef("video", b"unused"),
                NemotronVisualPlan(0, 0, "video", ((2, 2),) * 4, (1,) * 4),
                SimpleNamespace(__key__="range"),
                owned,
            )
    process.assert_not_called()
