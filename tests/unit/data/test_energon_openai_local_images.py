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

"""Tests for the nemotron4_openai_local_images cooker."""

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("megatron.energon")

pytestmark = pytest.mark.mcore

import torch
from megatron.energon import Cooker, NoCachePool
from PIL import Image
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast
from transformers.models.pixtral.image_processing_pixtral import PixtralImageProcessor
from transformers.models.pixtral.processing_pixtral import PixtralProcessor

from nemo_rl.data.energon.multimodal.cookers.nemotron4 import (
    cook_openai_local_images,
)
from nemo_rl.data.energon.multimodal.registry import COOKER_REGISTRY
from nemo_rl.data.energon.multimodal.task_encoders import nemotron4_visual
from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_multimodal import (
    Nemotron4MultiModalProcessorAdapter,
)
from nemo_rl.data.energon.multimodal.types import MediaRef

_ASSETS = Path(__file__).parent / "assets" / "n4_forge_v7"
# The dynamic budget of the NM4 runs (nemotron4_processor/processor_config.json).
_BUDGET = {
    "min_num_patches": 1,
    "max_num_patches": 12100,
    "downsample_factor": 2,
    "video_target_num_patches": 1024,
    "video_maintain_aspect_ratio": False,
}
_MEAN = torch.tensor(nemotron4_visual._CLIP_PIXEL_MEAN)[:, None, None]
_STD = torch.tensor(nemotron4_visual._CLIP_PIXEL_STD)[:, None, None]


class _DecodingCache:
    """A cache pool other than NoCachePool: the cooker decodes the image."""

    def to_cache(self, data: Any, name: str) -> Any:
        return data


def _rgb(path: Path, size=(40, 30), color=(200, 30, 60)) -> str:
    Image.new("RGB", size, color).save(path)
    return str(path)


def _transparent_rgba(path: Path, size=(56, 42)) -> str:
    """Fully transparent, with black stored under the alpha channel."""
    Image.fromarray(np.zeros((size[1], size[0], 4), dtype=np.uint8), "RGBA").save(path)
    return str(path)


def _transparent_palette(path: Path, size=(32, 24)) -> str:
    """Palette PNG whose index 0 (black) is transparent through tRNS."""
    image = Image.new("P", size, 0)
    image.putpalette([0, 0, 0, 255, 0, 0] + [0] * 762)
    image.save(path, transparency=0)
    return str(path)


def _crude(payload: dict[str, Any], subflavors: dict[str, Any] | None = None):
    return {
        "__key__": "row",
        "__restore_key__": ("row",),
        "__subflavors__": subflavors or {},
        "__sources__": (),
        "json": payload,
    }


@pytest.fixture(scope="module")
def images(tmp_path_factory) -> dict[str, str]:
    """The three test images, written once per module. No test changes them."""
    folder = tmp_path_factory.mktemp("images")
    return {
        "rgb": _rgb(folder / "rgb.png"),
        "rgba": _transparent_rgba(folder / "rgba.png"),
        "palette": _transparent_palette(folder / "palette.png"),
    }


def _row(images: dict[str, str]) -> dict[str, Any]:
    rgb, rgba, palette = images["rgb"], images["rgba"], images["palette"]
    return {
        "messages": [
            {"role": "system", "content": "be brief"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "first"},
                    {"type": "image_url", "image_url": rgb},
                    {"type": "text", "text": "second"},
                    {"type": "image_url", "image_url": {"url": rgba}},
                ],
            },
            {"role": "assistant", "content": "a1", "reasoning_content": "r1"},
            {
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": palette}}],
            },
            {"role": "assistant", "content": "a2"},
        ],
        "tools": [{"type": "function", "function": {"name": "f"}}],
        "image": ["relative/ignored.png"],
    }


def test_cooker_maps_parts_in_order_and_defers_decode_to_the_owner(images):
    payload = _row(images)
    original = deepcopy(payload)
    cooked = cook_openai_local_images(_crude(payload), cache=NoCachePool())

    assert payload == original
    assert cooked.messages[0] == original["messages"][0]
    assert cooked.messages[1]["content"] == [
        {"type": "text", "text": "first"},
        {"type": "image", "media_index": 0},
        {"type": "text", "text": "second"},
        {"type": "image", "media_index": 1},
    ]
    assert cooked.messages[2] == original["messages"][2]
    assert cooked.messages[3]["content"] == [{"type": "image", "media_index": 2}]
    assert cooked.tools == original["tools"]
    assert cooked.enable_thinking is None and cooked.reasoning_effort is None
    assert cooked.chat_template_preapplied is False

    paths = [
        original["messages"][1]["content"][1]["image_url"],
        original["messages"][1]["content"][3]["image_url"]["url"],
        original["messages"][3]["content"][0]["image_url"]["url"],
    ]
    expected = [((40, 30), "RGB"), ((56, 42), "RGBA"), ((32, 24), "P")]
    assert [ref.modality for ref in cooked.media] == ["image"] * 3
    for ref, path, ((width, height), mode) in zip(cooked.media, paths, expected):
        # Under the single-owner loader the cooker keeps undecoded file bytes.
        assert ref.value.get(None) == Path(path).read_bytes()
        metadata = dict(ref.metadata)
        assert (metadata["width"], metadata["height"], metadata["mode"]) == (
            width,
            height,
            mode,
        )
    assert [source.index for source in cooked.__sources__] == [
        "rgb.png",
        "rgba.png",
        "palette.png",
    ]


def test_cooker_reads_a_repeated_path_once(images, monkeypatch):
    payload = _row(images)
    payload["messages"][3]["content"].append(
        {"type": "image_url", "image_url": images["palette"]}
    )
    reads = []
    read_bytes = Path.read_bytes
    monkeypatch.setattr(
        Path, "read_bytes", lambda path: reads.append(str(path)) or read_bytes(path)
    )
    cooked = cook_openai_local_images(_crude(payload), cache=NoCachePool())
    assert sorted(reads) == sorted(images.values())
    assert cooked.messages[3]["content"] == [
        {"type": "image", "media_index": 2},
        {"type": "image", "media_index": 3},
    ]
    assert cooked.media[3].value.get(None) == cooked.media[2].value.get(None)


def test_decoding_cache_keeps_the_stored_mode_and_alpha(images):
    cooked = cook_openai_local_images(_crude(_row(images)), cache=_DecodingCache())
    rgb, rgba, palette = (ref.value for ref in cooked.media)
    assert all(isinstance(image, Image.Image) for image in (rgb, rgba, palette))
    assert (rgb.mode, rgba.mode, palette.mode) == ("RGB", "RGBA", "P")
    assert rgba.getextrema()[3] == (0, 0)
    assert palette.info["transparency"] == 0
    assert palette.convert("RGBA").getextrema()[3] == (0, 0)


@pytest.mark.parametrize(
    "labels",
    [
        {},
        {"enable_thinking": False},
        {"enable_thinking": True},
        {"reasoning_effort": "medium"},
        {"enable_thinking": True, "reasoning_effort": "max"},
    ],
)
def test_cooker_keeps_row_thinking_labels(images, labels):
    payload = {**_row(images), **labels}
    cooked = cook_openai_local_images(_crude(payload), cache=NoCachePool())
    assert cooked.enable_thinking == labels.get("enable_thinking")
    assert cooked.reasoning_effort == labels.get("reasoning_effort")


def test_cooker_keeps_source_conditioning(images):
    payload = {**_row(images), "dataset": "arxiv-figures"}
    subflavors = {
        "skip_chat_template": False,
        "train_only_on_last_assistant_turn": True,
        "reasoning_effort": "high",
    }
    cooked = cook_openai_local_images(_crude(payload, subflavors), cache=NoCachePool())
    assert cooked.__subflavors__ == {**subflavors, "dataset": "arxiv-figures"}
    assert cooked.chat_template_preapplied is False
    with pytest.raises(ValueError, match="do not support skip_chat_template"):
        cook_openai_local_images(
            _crude(_row(images), {"skip_chat_template": True}), cache=NoCachePool()
        )


def _set_part(payload: dict[str, Any], part: Any) -> dict[str, Any]:
    payload["messages"][1]["content"][1] = part
    return payload


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (
            lambda p: {**p, "media": [{"type": "image", "value": b""}]},
            "must not have a media manifest",
        ),
        (lambda p: {**p, "messages": []}, "non-empty messages list"),
        (lambda p: {**p, "messages": "text"}, "non-empty messages list"),
        (lambda p: {**p, "tools": {"name": "f"}}, "tools must be a list"),
        (
            lambda p: {**p, "messages": [*p["messages"], "assistant: hi"]},
            "messages must be objects",
        ),
        (lambda p: _set_part(p, "text"), "content parts must be objects"),
        (
            lambda p: _set_part(p, {"type": "image", "image": "x.png"}),
            "Unsupported OpenAI local-image content part 'image'",
        ),
        (
            lambda p: _set_part(p, {"type": "input_audio"}),
            "Unsupported OpenAI local-image content part 'input_audio'",
        ),
        (
            lambda p: _set_part(p, {"type": "image_url", "image_url": "rgb.png"}),
            "absolute local path",
        ),
        (
            lambda p: _set_part(
                p, {"type": "image_url", "image_url": {"url": "file:///x/rgb.png"}}
            ),
            "absolute local path",
        ),
        (
            lambda p: _set_part(p, {"type": "image_url", "image_url": {"path": "/x"}}),
            "absolute local path",
        ),
        (
            lambda p: _set_part(p, {"type": "image_url", "image_url": 7}),
            "absolute local path",
        ),
        (
            lambda p: _set_part(
                p, {"type": "image_url", "image_url": "/missing/image.png"}
            ),
            "Cannot find media file",
        ),
        (
            lambda p: {
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": "q"}]},
                    {"role": "assistant", "content": "a"},
                ]
            },
            "at least one image_url part",
        ),
    ],
)
def test_cooker_rejects_invalid_rows(images, mutate, match):
    payload = mutate(_row(images))
    with pytest.raises(ValueError, match=match):
        cook_openai_local_images(_crude(payload), cache=NoCachePool())


def _with_tool_call(payload: dict[str, Any], arguments: Any) -> dict[str, Any]:
    payload["messages"][2]["tool_calls"] = [
        {
            "id": "c1",
            "type": "function",
            "function": {"name": "f", "arguments": arguments},
        }
    ]
    payload["messages"].insert(
        3, {"role": "tool", "tool_call_id": "c1", "content": "result"}
    )
    return payload


@pytest.mark.parametrize(
    "arguments",
    [
        {"query": "cats", "limit": 3, "nested": {"flag": True}},
        {},
    ],
)
def test_cooker_parses_json_string_tool_arguments(images, arguments):
    as_object = cook_openai_local_images(
        _crude(_with_tool_call(_row(images), arguments)), cache=NoCachePool()
    )
    payload = _with_tool_call(_row(images), json.dumps(arguments))
    original = deepcopy(payload)
    as_string = cook_openai_local_images(_crude(payload), cache=NoCachePool())

    assert payload == original
    call = as_string.messages[2]["tool_calls"][0]
    assert call["function"]["arguments"] == arguments
    assert as_string.messages == as_object.messages


def _without_arguments(payload: dict[str, Any]) -> dict[str, Any]:
    payload = _with_tool_call(payload, None)
    del payload["messages"][2]["tool_calls"][0]["function"]["arguments"]
    return payload


@pytest.mark.parametrize("arguments", [None, "null"])
def test_cooker_maps_null_tool_arguments_to_an_empty_object(images, arguments):
    payload = _with_tool_call(_row(images), arguments)
    cooked = cook_openai_local_images(_crude(payload), cache=NoCachePool())
    assert cooked.messages[2]["tool_calls"][0]["function"]["arguments"] == {}


def test_cooker_keeps_rows_without_tool_arguments(images):
    cooked = cook_openai_local_images(
        _crude(_without_arguments(_row(images))), cache=NoCachePool()
    )
    assert "arguments" not in cooked.messages[2]["tool_calls"][0]["function"]


@pytest.mark.parametrize(
    ("mutate", "error", "match"),
    [
        (lambda p: _with_tool_call(p, "[1, 2]"), ValueError, "must be an object"),
        (lambda p: _with_tool_call(p, '"text"'), ValueError, "must be an object"),
        (lambda p: _with_tool_call(p, 7), ValueError, "must be an object"),
        (lambda p: _with_tool_call(p, "{not json"), json.JSONDecodeError, ""),
        (
            lambda p: {
                **p,
                "messages": [
                    *p["messages"][:2],
                    {**p["messages"][2], "tool_calls": {"id": "c1"}},
                    *p["messages"][3:],
                ],
            },
            ValueError,
            "tool_calls must be a list",
        ),
        (
            lambda p: {
                **p,
                "messages": [
                    *p["messages"][:2],
                    {**p["messages"][2], "tool_calls": ["f()"]},
                    *p["messages"][3:],
                ],
            },
            ValueError,
            "tool calls must be objects",
        ),
    ],
)
def test_cooker_rejects_invalid_tool_arguments(images, mutate, error, match):
    with pytest.raises(error, match=match):
        cook_openai_local_images(_crude(mutate(_row(images))), cache=NoCachePool())


def test_cooker_requires_a_cache_pool(images):
    with pytest.raises(ValueError, match="cache pool"):
        cook_openai_local_images(_crude(_row(images)))


def test_registry_entry_targets_the_nemotron_family():
    assert COOKER_REGISTRY.identity("nemotron4_openai_local_images") == {
        "key": "nemotron4_openai_local_images",
        "version": "1",
    }
    resolved = COOKER_REGISTRY.resolve_for_model_family(
        "nemotron4_openai_local_images", model_family="nemotron"
    )
    assert resolved is cook_openai_local_images
    # The loader creates a cache pool only for cookers that ask for one.
    assert Cooker(resolved).need_cache is True
    with pytest.raises(ValueError, match="does not support model family 'qwen'"):
        COOKER_REGISTRY.resolve_for_model_family(
            "nemotron4_openai_local_images", model_family="qwen"
        )


@pytest.fixture(scope="module")
def v7_processor() -> PixtralProcessor:
    config = json.loads((_ASSETS / "tokenizer.json").read_text())
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer.from_str(json.dumps(config)),
        unk_token="<unk>",
        chat_template=(_ASSETS / "chat_template.jinja").read_text(),
    )
    return PixtralProcessor(
        image_processor=PixtralImageProcessor(
            size={"longest_edge": 1540}, patch_size={"height": 14, "width": 14}
        ),
        tokenizer=tokenizer,
        chat_template=tokenizer.chat_template,
        patch_size=14,
        spatial_merge_size=2,
        # IDs 18/19/20 keep the fixture tokenizer's visual token spellings.
        image_token=tokenizer.convert_ids_to_tokens(18),
        image_break_token=tokenizer.convert_ids_to_tokens(20),
        image_end_token=tokenizer.convert_ids_to_tokens(19),
    )


def _adapter(processor: PixtralProcessor) -> Nemotron4MultiModalProcessorAdapter:
    # The task encoder options of the NM4 MIMO SFT runs.
    return Nemotron4MultiModalProcessorAdapter(
        processor=processor,
        max_sequence_length=524288,
        patch_dim=14,
        temporal_patch_size=1,
        prompt_format="processor_chat_template",
        thinking_trace_format="ultra",
        visual_geometry="dynamic",
        dynamic_image_budget=_BUDGET,
    )


def _pixels(adapter, cooked) -> list[torch.Tensor]:
    """Pixel values per image occurrence, through the encoder's media path."""
    encoded = adapter.preencode(cooked)
    pixels = []
    for plan in encoded.visual_plans:
        inputs, _ = adapter._process_media(cooked.media[plan.media_index], plan, cooked)
        pixels.append(inputs["pixel_values"].tensors[0][0])
    return pixels


def _normalized(color: tuple[int, int, int]) -> torch.Tensor:
    return (
        torch.tensor(color, dtype=torch.float32)[:, None, None] / 255 - _MEAN
    ) / _STD


@pytest.mark.parametrize("pool", [NoCachePool, _DecodingCache])
def test_processor_template_sees_transparent_pixels_as_white(
    images, v7_processor, pool
):
    pytest.importorskip("cv2")
    rgba = images["rgba"]
    palette = images["palette"]
    rgb = images["rgb"]
    payload = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": rgba}},
                    {"type": "text", "text": "Describe the figures."},
                    {"type": "image_url", "image_url": palette},
                    {"type": "image_url", "image_url": {"url": rgb}},
                ],
            },
            {"role": "assistant", "content": "answer_bravo"},
        ]
    }
    cooked = cook_openai_local_images(_crude(payload), cache=pool())
    adapter = _adapter(v7_processor)
    white, black, red = (
        _normalized((255, 255, 255)),
        _normalized((0, 0, 0)),
        _normalized((200, 30, 60)),
    )
    transparent, transparent_palette, opaque = _pixels(adapter, cooked)
    assert torch.allclose(transparent, white.expand_as(transparent), atol=1e-5)
    assert torch.allclose(
        transparent_palette, white.expand_as(transparent_palette), atol=1e-5
    )
    assert torch.allclose(opaque, red.expand_as(opaque), atol=1e-5)

    # An RGB conversion in the cooker would hand the encoder the black stored
    # under the alpha channel instead.
    converted = deepcopy(cooked)
    converted.media[0] = MediaRef(
        "image",
        Image.open(rgba).convert("RGB"),
        cooked.media[0].metadata,
    )
    dropped_alpha = _pixels(adapter, converted)[0]
    assert torch.allclose(dropped_alpha, black.expand_as(dropped_alpha), atol=1e-5)

    # The full post-encode path accepts the cooked row and supervises the answer.
    encoded = adapter.postencode(adapter.preencode(cooked))
    token_ids = torch.cat([message["token_ids"] for message in encoded.message_log])
    loss_mask = torch.cat(
        [message["token_loss_mask"] for message in encoded.message_log]
    )
    assert len(token_ids) == encoded.length
    assert (token_ids == 18).sum() > 0
    supervised = v7_processor.tokenizer.decode(token_ids[loss_mask.bool()].tolist())
    assert "answer_bravo" in supervised
    assert "Describe the figures." not in supervised


@pytest.mark.parametrize("pool", [NoCachePool, _DecodingCache])
@pytest.mark.parametrize("prompt_format", ["nemotron6-moe", "nemotron-h-5p5-reasoning"])
def test_legacy_prompt_formats_still_drop_alpha(
    images, v7_processor, pool, prompt_format
):
    """Legacy prompt formats keep the RGB conversion of the encoder.

    The cooker keeps the alpha channel, so the legacy result depends only on the
    encoder: it must still give the RGB stored under the alpha channel (black
    here), as the colleague's convert('RGB') cooker did.
    """
    rgba = images["rgba"]
    palette = images["palette"]
    payload = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": rgba}},
                    {"type": "image_url", "image_url": palette},
                ],
            },
            {"role": "assistant", "content": "answer"},
        ]
    }
    cooked = cook_openai_local_images(_crude(payload), cache=pool())
    adapter = Nemotron4MultiModalProcessorAdapter(
        processor=v7_processor,
        max_sequence_length=524288,
        patch_dim=14,
        temporal_patch_size=1,
        prompt_format=prompt_format,
        thinking_trace_format="ultra",
        visual_geometry="dynamic",
        dynamic_image_budget=_BUDGET,
    )
    black = _normalized((0, 0, 0))
    for index, (path, mode) in enumerate([(rgba, "RGBA"), (palette, "P")]):
        ref = cooked.media[index]
        # The cooker hands the encoder the stored mode, not an RGB image.
        assert dict(ref.metadata)["mode"] == mode
        if isinstance(ref.value, Image.Image):
            assert ref.value.mode == mode
        (plan,) = adapter._plan_visual_occurrences(
            [(index, ref)],
            video_selections={},
            num_tokens_available=524288,
            data_augment=False,
        )
        inputs, _ = adapter._process_media(ref, plan, cooked)
        pixels = inputs["pixel_values"].tensors[0][0]
        assert torch.allclose(pixels, black.expand_as(pixels), atol=1e-5)
        assert Image.open(path).convert("RGB").getextrema() == ((0, 0),) * 3


def _token_ids(adapter, payload: dict[str, Any]) -> list[int]:
    """Cook a row and render it with the V7 template, as the loader does."""
    cooked = cook_openai_local_images(_crude(payload), cache=NoCachePool())
    encoded = adapter.preencode(cooked)
    return torch.cat([m["token_ids"] for m in encoded.message_log]).tolist()


def _flat_call(payload: dict[str, Any]) -> dict[str, Any]:
    """The call form without a function key: name and arguments on the call."""
    call = payload["messages"][2]["tool_calls"][0]
    call.update(call.pop("function"))
    return payload


def test_tool_call_arguments_render_with_the_v7_template(images, v7_processor):
    adapter = _adapter(v7_processor)
    args = {"query": "cats", "limit": 3}
    with_args = _token_ids(adapter, _with_tool_call(_row(images), args))
    assert _token_ids(adapter, _with_tool_call(_row(images), json.dumps(args))) == (
        with_args
    )
    assert _token_ids(adapter, _flat_call(_with_tool_call(_row(images), args))) == (
        with_args
    )
    # An explicit null renders like a call without arguments.
    no_args = _token_ids(adapter, _without_arguments(_row(images)))
    for empty in (None, "null", {}, "{}"):
        assert _token_ids(adapter, _with_tool_call(_row(images), empty)) == no_args
    assert no_args != with_args
