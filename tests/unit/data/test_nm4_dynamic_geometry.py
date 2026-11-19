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

import copy
import inspect
from io import BytesIO

import numpy as np
import pytest
from pydantic import ValidationError

pytest.importorskip("megatron.energon")

pytestmark = pytest.mark.mcore

import torch
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from transformers.models.pixtral.image_processing_pixtral import PixtralImageProcessor
from transformers.models.pixtral.processing_pixtral import PixtralProcessor

from nemo_rl.data.energon import sft_dataloader
from nemo_rl.data.energon.config import (
    EnergonLoaderConfig,
    EnergonTaskEncoderOptions,
    NemotronMultimodalTaskEncoderOptions,
)
from nemo_rl.data.energon.multimodal.task_encoders import nemotron4_visual
from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_multimodal import (
    Nemotron4MultiModalTaskEncoder,
)
from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_visual import (
    _expand_visual_placeholders,
    _NemotronVisualProcessorAdapter,
    _VideoSelection,
)
from nemo_rl.data.energon.multimodal.task_encoders.nemotron_multimodal import (
    NemotronMultiModalTaskEncoder,
)
from nemo_rl.data.energon.multimodal.types import MediaRef

# nemotron4_processor/processor_config.json, the processor of the pre-1029 runs.
BUDGET = {
    "min_num_patches": 1,
    "max_num_patches": 12100,
    "downsample_factor": 2,
    "video_target_num_patches": 1024,
    "video_maintain_aspect_ratio": False,
}


@pytest.fixture(autouse=True)
def _skip_n4_template_check(monkeypatch: pytest.MonkeyPatch) -> None:
    # These tests cover geometry only; the toy tokenizer has no N4 chat-template ids.
    # raising=False: branches without the native N4 template have no validator.
    monkeypatch.setattr(
        nemotron4_visual,
        "validate_n4_processor_template",
        lambda *a, **k: None,
        raising=False,
    )


@pytest.fixture
def processor() -> PixtralProcessor:
    """An NM4 HF-export-like processor: longest_edge only, no patch budget."""
    vocab = {"[UNK]": 0, "<img>": 1, "<img_break>": 2, "</img>": 3, "<image>": 4}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PixtralProcessor(
        image_processor=PixtralImageProcessor(
            size={"longest_edge": 1036}, patch_size={"height": 14, "width": 14}
        ),
        tokenizer=PreTrainedTokenizerFast(
            tokenizer_object=tokenizer,
            unk_token="[UNK]",
            additional_special_tokens=["<img>", "<img_break>", "</img>", "<image>"],
        ),
        patch_size=14,
        spatial_merge_size=2,
        image_token="<img>",
        image_break_token="<img_break>",
        image_end_token="</img>",
    )


@pytest.fixture
def legacy_processor(processor: PixtralProcessor) -> PixtralProcessor:
    """The pre-1029 processor: the same budget stored on the image processor."""
    legacy = copy.deepcopy(processor)
    image_processor = legacy.image_processor
    image_processor.min_num_patches = BUDGET["min_num_patches"]
    image_processor.max_num_patches = BUDGET["max_num_patches"]
    image_processor._downsample_factor = BUDGET["downsample_factor"]
    image_processor.video_target_num_patches = BUDGET["video_target_num_patches"]
    image_processor.video_maintain_aspect_ratio = BUDGET["video_maintain_aspect_ratio"]
    image_processor.patch_size = 14
    legacy.image_token = "<image>"
    legacy.image_token_id = 4
    return legacy


def _adapter(
    processor: PixtralProcessor, **overrides
) -> _NemotronVisualProcessorAdapter:
    kwargs = {
        "max_sequence_length": 524288,
        "patch_dim": 14,
        "temporal_patch_size": 1,
        "prompt_format": "processor_chat_template",
        **overrides,
    }
    return _NemotronVisualProcessorAdapter(processor=processor, **kwargs)


def _dynamic_adapter(processor: PixtralProcessor) -> _NemotronVisualProcessorAdapter:
    return _adapter(processor, visual_geometry="dynamic", dynamic_image_budget=BUDGET)


def _legacy_adapter(processor: PixtralProcessor) -> _NemotronVisualProcessorAdapter:
    return _adapter(processor, prompt_format="nemotron6-moe")


def _image_ref(width: int, height: int) -> MediaRef:
    return MediaRef(
        "image",
        Image.new("RGB", (width, height), (40, 120, 200)),
        (("width", width), ("height", height)),
    )


def _video_frame_ref(width: int, height: int) -> MediaRef:
    frame = torch.full((3, height, width), 90, dtype=torch.uint8)
    return MediaRef(
        "video_frame",
        frame,
        (("video_width", width), ("video_height", height), ("timestamp", 1.5)),
    )


def _plan(adapter: _NemotronVisualProcessorAdapter, ref: MediaRef):
    (plan,) = adapter._plan_visual_occurrences(
        [(0, ref)],
        video_selections={},
        num_tokens_available=524288,
        data_augment=False,
    )
    return plan


@pytest.mark.parametrize(
    "ref,patches",
    [
        (_image_ref(1920, 1080), (138, 78)),
        (_image_ref(3840, 2160), (146, 82)),
        (_image_ref(2048, 2048), (110, 110)),
        (_image_ref(300, 200), (22, 16)),
        (_video_frame_ref(1280, 720), (32, 32)),
    ],
)
def test_dynamic_geometry_matches_pre_1029_plan(
    processor: PixtralProcessor,
    legacy_processor: PixtralProcessor,
    ref: MediaRef,
    patches: tuple[int, int],
) -> None:
    dynamic = _plan(_dynamic_adapter(processor), ref)
    legacy = _plan(_legacy_adapter(legacy_processor), ref)
    assert dynamic.patch_sizes == legacy.patch_sizes == (patches,)
    assert dynamic.embedding_widths == legacy.embedding_widths
    assert dynamic.num_embeddings == patches[0] * patches[1] // 4
    # Only the native template adds row delimiters.
    assert legacy.row_widths == ()
    assert dynamic.row_widths == (patches[0] // 2,)
    assert dynamic.num_visual_tokens == dynamic.num_embeddings + patches[1] // 2 - 1


@pytest.mark.parametrize("aug_scale,side", [(1.0, 32), (4.0, 16)])
def test_dynamic_geometry_matches_pre_1029_video_plan(
    processor: PixtralProcessor,
    legacy_processor: PixtralProcessor,
    aug_scale: float,
    side: int,
) -> None:
    ref = MediaRef("video", None, (("video_width", 1280), ("video_height", 720)))
    selections = {
        0: _VideoSelection(
            timestamps=(0.0, 0.5, 1.0, 1.5), aug_scale_frames_up=aug_scale
        )
    }

    def plan(adapter: _NemotronVisualProcessorAdapter):
        (result,) = adapter._plan_visual_occurrences(
            [(0, ref)],
            video_selections=selections,
            num_tokens_available=524288,
            data_augment=False,
        )
        return result

    dynamic = plan(_dynamic_adapter(processor))
    legacy = plan(_legacy_adapter(legacy_processor))
    assert dynamic.patch_sizes == legacy.patch_sizes == ((side, side),) * 4
    assert dynamic.embedding_widths == legacy.embedding_widths
    assert dynamic.embedding_widths == (side * side // 4,) * 4
    # One row delimiter width per frame; legacy video has none.
    assert legacy.row_widths == ()
    assert dynamic.row_widths == (side // 2,) * 4
    assert dynamic.num_visual_tokens == dynamic.num_embeddings + 4 * (side // 2 - 1)


def test_dynamic_geometry_uses_processor_budget_when_present(
    processor: PixtralProcessor, legacy_processor: PixtralProcessor
) -> None:
    from_processor = _adapter(legacy_processor, visual_geometry="dynamic")
    ref = _image_ref(1920, 1080)
    # The processor's own budget is used, not the nemotron4_processor fallback.
    assert from_processor._dynamic_image_budget is None
    assert (
        _plan(from_processor, ref).patch_sizes
        == _plan(_dynamic_adapter(processor), ref).patch_sizes
        == ((138, 78),)
    )


def test_dynamic_geometry_expands_rows_like_hf_processor(
    processor: PixtralProcessor,
) -> None:
    adapter = _dynamic_adapter(processor)
    plan = _plan(adapter, _image_ref(1920, 1080))
    ids = processor.tokenizer
    image_id = ids.convert_tokens_to_ids("<img>")
    break_id = ids.convert_tokens_to_ids("<img_break>")
    end_id = ids.convert_tokens_to_ids("</img>")
    log = [
        {
            "token_ids": torch.tensor([image_id, end_id]),
            "token_loss_mask": torch.zeros(2, dtype=torch.long),
            "visual_placeholder_positions": [0],
        }
    ]
    _expand_visual_placeholders(
        log,
        [plan],
        image_token_id=adapter._image_token_id,
        image_break_token_id=adapter._image_break_token_id,
    )
    # 39 rows of 69 image tokens; the HF processor ends the last row with </img>.
    row = [image_id] * 69
    expected = (row + [break_id]) * 38 + row + [end_id]
    assert log[0]["token_ids"].tolist() == expected


def test_default_geometry_is_dynamic_with_nemotron4_budget(
    processor: PixtralProcessor,
) -> None:
    # The processor has no budget (like the NM4 HF exports), so the default falls
    # back to the nemotron4_processor budget.
    default = _adapter(processor)
    assert default.visual_geometry == "dynamic"
    plan = _plan(default, _image_ref(1920, 1080))
    assert plan.patch_sizes == ((138, 78),)
    assert plan.row_widths == (69,)
    # Same adapter fingerprint (it keys packing groups) as the explicit setting.
    assert default.fingerprint == _dynamic_adapter(processor).fingerprint


def test_explicit_hf_geometry_keeps_the_old_behavior(
    processor: PixtralProcessor,
) -> None:
    hf = _adapter(processor, visual_geometry="hf")
    # A 1920x1080 image resizes to the processor's 1036 longest edge.
    assert _plan(hf, _image_ref(1920, 1080)).patch_sizes == ((74, 42),)
    # A different packing group key from the dynamic default.
    assert hf.fingerprint != _dynamic_adapter(processor).fingerprint


def test_partial_processor_budget_fails_at_construction(
    processor: PixtralProcessor,
) -> None:
    processor.image_processor.max_num_patches = 12100
    with pytest.raises(ValueError, match="unusable patch budget"):
        _adapter(processor)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"visual_geometry": "tiled"}, "Unsupported Nemotron visual geometry"),
        (
            {"visual_geometry": "hf", "prompt_format": "nemotron6-moe"},
            "requires processor_chat_template",
        ),
        (
            {"visual_geometry": "hf", "dynamic_image_budget": BUDGET},
            "requires visual_geometry 'dynamic'",
        ),
        (
            {
                "visual_geometry": "dynamic",
                "dynamic_image_budget": {"max_num_patches": 12100},
            },
            "Field required",
        ),
        (
            {
                "visual_geometry": "dynamic",
                "dynamic_image_budget": {**BUDGET, "downsample_factor": 4},
            },
            "Input should be 2",
        ),
        (
            {
                "visual_geometry": "dynamic",
                "dynamic_image_budget": {**BUDGET, "min_num_patches": 20000},
            },
            "min_num_patches must not exceed",
        ),
    ],
)
def test_bad_geometry_config_fails_at_construction(
    processor: PixtralProcessor, kwargs: dict, match: str
) -> None:
    # The adapter validates the budget itself, for python_file encoders whose options
    # do not go through EnergonTaskEncoderOptions.
    with pytest.raises(ValueError, match=match):
        _adapter(processor, **kwargs)


class _CapturingEncoder:
    kwargs: dict = {}

    def __init__(self, **kwargs) -> None:
        type(self).kwargs = kwargs


def _loader_config(name: str, options: dict) -> EnergonLoaderConfig:
    return EnergonLoaderConfig(
        model_family="nemotron",
        task_encoder={
            "name": name,
            "options": options,
            "packing": {
                "name": "balanced_greedy_knapsack",
                "buffer_size": 8,
                "options": {},
            },
        },
        cookers=[],
    )


def _loader_encoder_kwargs(
    monkeypatch: pytest.MonkeyPatch, name: str, options: dict, packing: bool = True
) -> dict:
    """Run the real loader option path, capturing what reaches the encoder."""
    monkeypatch.setattr(
        sft_dataloader.TASK_ENCODER_REGISTRY,
        "resolve_configured",
        lambda *args, **kwargs: _CapturingEncoder,
    )
    config = _loader_config(name, options)
    if not packing:
        config.task_encoder.packing = None
    sft_dataloader._task_encoder(
        loader_config=config,
        adapter=None,
        include_source_ids=False,
        max_sequence_length=524288,
        tokenizer=None,
        only_unmask_final=False,
        sequence_length_pad_multiple=128,
    )
    return _CapturingEncoder.kwargs


def test_loader_forwards_dynamic_geometry_to_nm4_encoder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kwargs = _loader_encoder_kwargs(
        monkeypatch,
        "nemotron4_multimodal",
        {
            "prompt_format": "processor_chat_template",
            "visual_geometry": "dynamic",
            "dynamic_image_budget": BUDGET,
        },
    )
    assert kwargs["visual_geometry"] == "dynamic"
    assert kwargs["dynamic_image_budget"] == BUDGET


def test_loader_keeps_legacy_encoder_kwargs_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The legacy encoder takes no **kwargs; the new defaults must not reach it.
    kwargs = _loader_encoder_kwargs(
        monkeypatch, "nemotron_multimodal", {"prompt_format": "nemotron6-moe"}
    )
    assert "visual_geometry" not in kwargs
    assert "dynamic_image_budget" not in kwargs
    inspect.signature(NemotronMultiModalTaskEncoder.__init__).bind_partial(**kwargs)


def test_loader_rejects_dynamic_geometry_for_legacy_encoder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        _loader_encoder_kwargs(
            monkeypatch,
            "nemotron_multimodal",
            {"prompt_format": "nemotron6-moe", "visual_geometry": "dynamic"},
        )


_TEMPLATE = {"prompt_format": "processor_chat_template"}
_LEGACY = {"prompt_format": "nemotron6-moe"}


@pytest.mark.parametrize(
    "name,options,expected",
    [
        # The new default is recorded, so the same YAML cannot resume and switch
        # geometry; an explicit "hf" keeps the identity saved before the option.
        (
            "nemotron4_multimodal",
            _TEMPLATE,
            {**_TEMPLATE, "visual_geometry": "dynamic"},
        ),
        (
            "nemotron4_multimodal",
            {**_TEMPLATE, "visual_geometry": "dynamic"},
            {**_TEMPLATE, "visual_geometry": "dynamic"},
        ),
        ("nemotron4_multimodal", {**_TEMPLATE, "visual_geometry": "hf"}, _TEMPLATE),
        (
            "nemotron4_multimodal",
            {**_TEMPLATE, "tokenizer_backend": "gigatoken"},
            {**_TEMPLATE, "visual_geometry": "dynamic"},
        ),
        # Legacy prompt formats and the other encoders keep the plain dump.
        ("nemotron4_multimodal", _LEGACY, _LEGACY),
        ("nemotron_multimodal", _TEMPLATE, _TEMPLATE),
        ("generic_sft", _LEGACY, _LEGACY),
    ],
)
def test_loader_identity_records_the_effective_geometry(
    name: str, options: dict, expected: dict
) -> None:
    loader = sft_dataloader._identity_loader_config(_loader_config(name, options))
    assert loader["task_encoder"]["options"] == expected


def test_old_identity_reports_the_geometry_change_on_resume() -> None:
    current = sft_dataloader._identity_loader_config(
        _loader_config("nemotron4_multimodal", _TEMPLATE)
    )["task_encoder"]["options"]
    differences = sft_dataloader._identity_differences(_TEMPLATE, current)
    assert differences == ["visual_geometry added 'dynamic'"]


def _noise_rgba(width: int, height: int) -> Image.Image:
    """Random pixels; the left third is fully transparent with black stored under it."""
    rng = np.random.default_rng(0)
    array = rng.integers(0, 256, (height, width, 4), dtype=np.uint8)
    array[..., 3] = 255
    array[:, : width // 3] = 0
    return Image.fromarray(array, "RGBA")


def _export_reference(image: Image.Image, width: int, height: int) -> torch.Tensor:
    """The NM4 export processor transform, written out step by step."""
    cv2 = pytest.importorskip("cv2")
    rgba = image.convert("RGBA")
    white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    flat = np.asarray(Image.alpha_composite(white, rgba).convert("RGB"))
    scaled = flat.astype(np.float32) / 255.0
    resized = cv2.resize(scaled, (width, height), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(np.ascontiguousarray(resized)).permute(2, 0, 1)
    mean = torch.tensor(nemotron4_visual._CLIP_PIXEL_MEAN)[:, None, None]
    std = torch.tensor(nemotron4_visual._CLIP_PIXEL_STD)[:, None, None]
    return (tensor - mean) / std


def _png_bytes(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.mark.parametrize("payload", ["pil", "bytes", "str"])
@pytest.mark.parametrize("size", [(1920, 1080), (301, 199)])
def test_processor_template_pixels_match_nm4_export_transform(
    processor: PixtralProcessor, payload: str, size: tuple[int, int], tmp_path
) -> None:
    # Skip, not fail, where the worker environment has no cv2.
    pytest.importorskip("cv2")
    image = _noise_rgba(*size)
    if payload == "pil":
        value = image
    elif payload == "bytes":
        value = _png_bytes(image)
    else:
        path = tmp_path / "image.png"
        image.save(path)
        value = str(path)
    ref = MediaRef("image", value, (("width", size[0]), ("height", size[1])))
    adapter = _dynamic_adapter(processor)
    plan = _plan(adapter, ref)
    inputs, _ = adapter._process_media(ref, plan, None)
    ((width, height),) = plan.patch_sizes
    pixels = inputs["pixel_values"].tensors[0][0]
    expected = _export_reference(image, width * 14, height * 14)
    assert pixels.shape == expected.shape
    assert torch.allclose(pixels, expected, atol=1e-6)
    # The transparent third is white after normalization, not the stored black.
    white = (1 - torch.tensor(nemotron4_visual._CLIP_PIXEL_MEAN)) / torch.tensor(
        nemotron4_visual._CLIP_PIXEL_STD
    )
    assert torch.allclose(
        pixels[:, :, : width * 14 // 4], white[:, None, None], atol=1e-5
    )


def test_processor_template_video_frame_pixels_match_nm4_export_transform(
    processor: PixtralProcessor,
) -> None:
    pytest.importorskip("cv2")
    # Random pixels, so a different resize filter cannot match by accident.
    rng = np.random.default_rng(0)
    frame = torch.from_numpy(rng.integers(0, 256, (3, 720, 1280), dtype=np.uint8))
    ref = MediaRef(
        "video_frame",
        frame,
        (("video_width", 1280), ("video_height", 720), ("timestamp", 1.5)),
    )
    adapter = _dynamic_adapter(processor)
    plan = _plan(adapter, ref)
    inputs, embeddings = adapter._process_media(ref, plan, None)
    ((width, height),) = plan.patch_sizes
    pixels = inputs["pixel_values"].tensors[0][0]
    image = Image.fromarray(frame.permute(1, 2, 0).numpy(), "RGB")
    expected = _export_reference(image, width * 14, height * 14)
    assert pixels.shape == expected.shape
    assert torch.allclose(pixels, expected, atol=1e-6)
    assert embeddings == plan.num_embeddings


def test_n4_encoder_needs_cv2_for_dynamic_processor_template(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nemo_rl.data.energon.multimodal.task_encoders import nemotron4_multimodal

    find_spec = nemotron4_multimodal.importlib.util.find_spec
    monkeypatch.setattr(
        nemotron4_multimodal.importlib.util,
        "find_spec",
        lambda name, *args: None if name == "cv2" else find_spec(name, *args),
    )
    with pytest.raises(ImportError, match="opencv-python-headless"):
        nemotron4_multimodal.Nemotron4MultiModalTaskEncoder(
            adapter=None,
            cooker_functions=[],
            include_source_ids=False,
            prompt_format="processor_chat_template",
        )


def test_legacy_prompt_format_keeps_pil_pixels(
    legacy_processor: PixtralProcessor,
) -> None:
    image = _noise_rgba(640, 480)
    ref = MediaRef("image", _png_bytes(image), (("width", 640), ("height", 480)))
    adapter = _legacy_adapter(legacy_processor)
    plan = _plan(adapter, ref)
    inputs, _ = adapter._process_media(ref, plan, None)
    ((width, height),) = plan.patch_sizes
    resized = np.array(image.convert("RGB").resize((width * 14, height * 14)))
    tensor = torch.from_numpy(resized).permute(2, 0, 1).float() / 255
    mean = torch.tensor(nemotron4_visual._CLIP_PIXEL_MEAN)[:, None, None]
    std = torch.tensor(nemotron4_visual._CLIP_PIXEL_STD)[:, None, None]
    assert torch.equal(inputs["pixel_values"].tensors[0][0], (tensor - mean) / std)


@pytest.mark.parametrize(
    "options,match",
    [
        (
            {"dynamic_image_budget": {**BUDGET, "downsample_factor": 3}},
            "downsample_factor",
        ),
        (
            {"dynamic_image_budget": {**BUDGET, "min_num_patches": 20000}},
            "min_num_patches must not exceed",
        ),
        (
            {"dynamic_image_budget": {**BUDGET, "video_target_num_patches": 1000}},
            "perfect square",
        ),
        (
            {"prompt_format": "nemotron6-moe", "visual_geometry": "hf"},
            "requires processor_chat_template",
        ),
        (
            {"visual_geometry": "hf", "dynamic_image_budget": BUDGET},
            "requires visual_geometry 'dynamic'",
        ),
    ],
)
def test_task_encoder_options_reject_bad_geometry_at_parse_time(
    options: dict, match: str
) -> None:
    with pytest.raises(ValidationError, match=match):
        EnergonTaskEncoderOptions.model_validate(
            {"prompt_format": "processor_chat_template", **options}
        )


def test_task_encoder_options_accept_non_square_video_target_with_aspect() -> None:
    budget = {
        **BUDGET,
        "video_target_num_patches": 1000,
        "video_maintain_aspect_ratio": True,
    }
    options = EnergonTaskEncoderOptions.model_validate(
        {"prompt_format": "processor_chat_template", "dynamic_image_budget": budget}
    )
    assert options.dynamic_image_budget.video_target_num_patches == 1000


def test_loader_identity_covers_python_file_subclasses(tmp_path) -> None:
    encoder_file = tmp_path / "my_encoder.py"
    encoder_file.write_text(
        "from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_multimodal import (\n"
        "    Nemotron4MultiModalTaskEncoder,\n"
        ")\n\n\n"
        "class MyEncoder(Nemotron4MultiModalTaskEncoder):\n"
        "    pass\n"
    )
    config = _loader_config(
        "nemotron4_multimodal", {"prompt_format": "processor_chat_template"}
    )
    config.task_encoder.name = None
    config.task_encoder.python_file = str(encoder_file)
    config.task_encoder.object_name = "MyEncoder"
    loader = sft_dataloader._identity_loader_config(config)
    assert loader["task_encoder"]["options"]["visual_geometry"] == "dynamic"


def test_loader_builds_an_encoder_without_packing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Recipes such as the generic_sft examples set packing: null.
    kwargs = _loader_encoder_kwargs(monkeypatch, "generic_sft", {}, packing=False)
    assert kwargs["sequence_length_pad_multiple"] == 128
    assert kwargs["packer"] is None


@pytest.mark.parametrize(
    "model, encoder",
    [
        (NemotronMultimodalTaskEncoderOptions, NemotronMultiModalTaskEncoder),
        (EnergonTaskEncoderOptions, Nemotron4MultiModalTaskEncoder),
    ],
)
def test_options_fields_are_encoder_parameters(model, encoder) -> None:
    assert set(model.model_fields) <= set(
        inspect.signature(encoder.__init__).parameters
    )


@pytest.mark.parametrize("value", [None, 4])
def test_loader_rejects_media_thread_option_for_other_encoder(
    monkeypatch, value
) -> None:
    with pytest.raises(ValidationError, match="media_preprocessing_num_threads"):
        _loader_encoder_kwargs(
            monkeypatch,
            "nemotron_multimodal",
            {"media_preprocessing_num_threads": value},
        )


def test_loader_forwards_media_thread_option_to_nm4(monkeypatch) -> None:
    kwargs = _loader_encoder_kwargs(
        monkeypatch, "nemotron4_multimodal", {"media_preprocessing_num_threads": 4}
    )
    inspect.signature(Nemotron4MultiModalTaskEncoder.__init__).bind_partial(**kwargs)
    assert kwargs["media_preprocessing_num_threads"] == 4


@pytest.mark.parametrize(
    "name,encoder_type,backend",
    [
        ("nemotron_multimodal", NemotronMultiModalTaskEncoder, None),
        ("nemotron4_multimodal", Nemotron4MultiModalTaskEncoder, "installed"),
        ("nemotron4_multimodal", Nemotron4MultiModalTaskEncoder, "gigatoken"),
    ],
)
def test_loader_kwargs_bind_to_real_encoder_signature(
    monkeypatch: pytest.MonkeyPatch, name: str, encoder_type: type, backend: str | None
) -> None:
    options = {"prompt_format": "nemotron6-moe"}
    if backend is not None:
        options["tokenizer_backend"] = backend
    kwargs = _loader_encoder_kwargs(monkeypatch, name, options)
    inspect.signature(encoder_type.__init__).bind(None, **kwargs)


def test_loader_rejects_gigatoken_for_older_encoder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValidationError, match="tokenizer_backend"):
        _loader_encoder_kwargs(
            monkeypatch,
            "nemotron_multimodal",
            {"tokenizer_backend": "gigatoken"},
        )
