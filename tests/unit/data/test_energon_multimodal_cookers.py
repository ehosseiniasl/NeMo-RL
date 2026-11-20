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

from copy import deepcopy
from dataclasses import FrozenInstanceError
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from PIL import Image, ImageFile

pytest.importorskip("megatron.energon")
pytest.importorskip("megatron.core")

pytestmark = pytest.mark.mcore

from megatron.energon import Cooker

from nemo_rl.data.energon.multimodal.cookers import nemotron4
from nemo_rl.data.energon.multimodal.cookers.generic import cook_conversation
from nemo_rl.data.energon.multimodal.cookers.nemotron import (
    cook_nemotron_conversation,
)
from nemo_rl.data.energon.multimodal.task_encoders import nemotron4_visual
from nemo_rl.data.energon.multimodal.task_encoders.generic_sft import (
    _reject_row_turn_loss,
)

_EXPLICIT = {"loss_mask_mode": "explicit_assistant_turns"}


def _sample(payload, **members):
    return {
        "__key__": "sample-0",
        "__restore_key__": ("sample-0",),
        "__subflavors__": {},
        "__sources__": (),
        "json": payload,
        **members,
    }


class _FakeMediaStore:
    def get_path(self):
        return "/data/media"

    def get_media_metadata(self, path):
        return SimpleNamespace(width=80, height=40)


class _FakeCache:
    def get_lazy(self, store, path):
        return ("lazy", store.get_path(), path)


def test_nemotron_conversation_cooker_loads_fragment_media_from_aux_store():
    sample = _sample(
        {
            "conversation": [
                {
                    "sender": "user",
                    "fragments": [
                        {"t": "image", "value": "data/example.png"},
                        {"t": "text", "value": "Describe it."},
                    ],
                },
                {
                    "sender": "assistant",
                    "fragments": [{"t": "text", "value": "A diagram."}],
                },
            ]
        }
    )

    cooked = cook_nemotron_conversation(
        sample,
        cache=_FakeCache(),
        media_source=_FakeMediaStore(),
    )

    assert cooked.media[0].value == ("lazy", "/data/media", "data/example.png")
    assert cooked.media[0].metadata == (("height", 40), ("width", 80))
    assert cooked.messages[0]["content"] == [
        {"type": "image", "media_index": 0},
        {"type": "text", "text": "Describe it."},
    ]
    assert cooked.__sources__[-1].index == "data/example.png"
    assert Cooker(cook_nemotron_conversation).need_cache


def test_nm4_conversation_cooker_keeps_tools_media_and_assistant_turn_masks():
    tools = [{"type": "function", "function": {"name": "click", "parameters": {}}}]
    call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "click", "arguments": {"x": 1}},
    }
    sample = _sample(
        {
            "tools": tools,
            "conversation": [
                {"sender": "user", "fragments": ["Open the page."]},
                {
                    "sender": "assistant",
                    "fragments": [""],
                    "reasoning_content": "The button is at x=1.",
                    "tool_calls": [call],
                    "train_on_message": False,
                },
                {
                    "sender": "tool",
                    "tool_call_id": "call_1",
                    "fragments": [{"t": "image", "value": "data/example.png"}],
                },
                {
                    "sender": "assistant",
                    "fragments": ["Done."],
                    "train_on_message": True,
                },
            ],
        }
    )
    sample["__subflavors__"] = {"loss_mask_mode": "explicit_assistant_turns"}

    cooked = nemotron4.cook_nemotron_conversation(
        sample, cache=_FakeCache(), media_source=_FakeMediaStore()
    )

    assert cooked.tools == tools
    assert cooked.messages[1:] == [
        {
            "role": "assistant",
            "content": [{"type": "text", "text": ""}],
            "tool_calls": [call],
            "reasoning_content": "The button is at x=1.",
            "train_on_message": False,
        },
        {
            "role": "tool",
            "content": [{"type": "image", "media_index": 0}],
            "tool_call_id": "call_1",
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "Done."}],
            "train_on_message": True,
        },
    ]
    assert cooked.media[0].value == ("lazy", "/data/media", "data/example.png")


def test_nm4_conversation_cooker_without_tools_or_masks_adds_no_fields():
    cooked = nemotron4.cook_nemotron_conversation(
        _sample(
            {
                "conversation": [
                    {"sender": "user", "fragments": ["Q"]},
                    {"sender": "assistant", "fragments": ["A"]},
                ]
            }
        )
    )

    assert cooked.tools is None
    assert cooked.messages == [
        {"role": "user", "content": [{"type": "text", "text": "Q"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "A"}]},
    ]


@pytest.mark.parametrize(
    "assistant,subflavors,match",
    [
        ({"train_on_message": True}, {}, "requires loss_mask_mode"),
        ({"loss": True}, {}, "take assistant loss as train_on_message"),
        ({"loss": True}, _EXPLICIT, "take assistant loss as train_on_message"),
    ],
    ids=["mask_without_mode", "loss_without_mode", "loss_with_mode"],
)
def test_nm4_conversation_cooker_rejects_misplaced_loss_fields(
    assistant, subflavors, match
):
    sample = _sample(
        {
            "conversation": [
                {"sender": "user", "fragments": ["Q"]},
                {"sender": "assistant", "fragments": ["A"], **assistant},
            ]
        }
    )
    sample["__subflavors__"] = subflavors

    with pytest.raises(ValueError, match=match):
        nemotron4.cook_nemotron_conversation(sample)


@pytest.mark.parametrize(
    "call",
    [
        {"id": "call_1", "function": {"name": "click", "arguments": '{"x": 1}'}},
        {"name": "click", "arguments": '{"x": 1}'},
    ],
    ids=["function_wrapper", "flat_call"],
)
def test_nm4_conversation_cooker_parses_string_tool_call_arguments(call):
    payload = {
        "conversation": [
            {"sender": "user", "fragments": ["Open the page."]},
            {"sender": "assistant", "fragments": [""], "tool_calls": [call]},
        ]
    }
    original = deepcopy(payload)

    cooked = nemotron4.cook_nemotron_conversation(_sample(payload))

    cooked_call = cooked.messages[1]["tool_calls"][0]
    assert cooked_call.get("function", cooked_call)["arguments"] == {"x": 1}
    assert payload == original


@pytest.mark.parametrize(
    "tools",
    [{"type": "function"}, '[{"type": "function"}]'],
    ids=["dict", "json_string"],
)
def test_nm4_conversation_cooker_rejects_tools_that_are_not_a_list(tools):
    sample = _sample(
        {
            "tools": tools,
            "conversation": [
                {"sender": "user", "fragments": ["Q"]},
                {"sender": "assistant", "fragments": ["A"]},
            ],
        }
    )

    with pytest.raises(ValueError, match="tools field must be a list"):
        nemotron4.cook_nemotron_conversation(sample)


def _two_turn(first=None, second=None, user=None, **members):
    return {
        "conversation": [
            {"sender": "user", "fragments": ["Q1"], **(user or {})},
            {"sender": "assistant", "fragments": ["A1"], **(first or {})},
            {"sender": "user", "fragments": ["Q2"]},
            {"sender": "assistant", "fragments": ["A2"], **(second or {})},
        ],
        **members,
    }


def test_nm4_conversation_cooker_treats_empty_tools_as_absent():
    cooked = nemotron4.cook_nemotron_conversation(_sample(_two_turn(tools=[])))

    assert cooked.tools is None


_ON = {"train_on_message": True}
_OFF = {"train_on_message": False}


@pytest.mark.parametrize(
    "first,second,user,extra,match",
    [
        (_OFF, _OFF, None, {}, "requires one selected turn"),
        (_ON, None, None, {}, "boolean train_on_message"),
        (_ON, {"train_on_message": "yes"}, None, {}, "boolean train_on_message"),
        (_ON, _ON, _ON, {}, "only valid on assistant turns"),
        (
            _ON,
            _OFF,
            None,
            {"train_only_on_last_assistant_turn": True},
            "incompatible with last-assistant-only",
        ),
        (
            _ON,
            _OFF,
            None,
            {
                "train_only_on_last_assistant_turn": True,
                "tool_response_as_turn_boundary": True,
            },
            "incompatible with tool-response boundaries",
        ),
        (
            _ON,
            _OFF,
            None,
            {"skip_chat_template": True},
            "incompatible with skip_chat_template",
        ),
    ],
    ids=[
        "no_selected_turn",
        "missing_mask",
        "non_bool_mask",
        "selected_user_turn",
        "last_assistant_only",
        "tool_response_boundary",
        "skip_chat_template",
    ],
)
def test_nm4_encoder_rejects_invalid_explicit_masks_from_fragment_cooker(
    first, second, user, extra, match
):
    sample = _sample(_two_turn(first, second, user))
    sample["__subflavors__"] = {**_EXPLICIT, **extra}
    cooked = nemotron4.cook_nemotron_conversation(sample)

    with pytest.raises(ValueError, match=match):
        nemotron4_visual._tokenize_nemotron_sample(
            cooked,
            deepcopy(cooked.messages),
            processor=SimpleNamespace(tokenizer=None),
            prompt_format="nemotron6-moe",
            image_token_id=18,
        )


@pytest.mark.parametrize(
    "first,second,rejected",
    [(_ON, _ON, False), (_ON, _OFF, True), (_OFF, _ON, True)],
    ids=["all_selected", "last_masked", "first_masked"],
)
def test_generic_sft_rejects_masked_turns_from_fragment_cooker(first, second, rejected):
    sample = _sample(_two_turn(first, second))
    sample["__subflavors__"] = dict(_EXPLICIT)
    cooked = nemotron4.cook_nemotron_conversation(sample)

    if not rejected:
        _reject_row_turn_loss(cooked)
        return
    with pytest.raises(ValueError, match="generic_sft task encoder"):
        _reject_row_turn_loss(cooked)


def test_generic_cooker_freezes_explicit_media_metadata_without_opening_media():
    media_value = object()
    cooked = cook_conversation(
        _sample(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "image", "media_index": 0}],
                    }
                ],
                "media": [
                    {
                        "type": "image",
                        "value": media_value,
                        "metadata": {"width": 32, "height": 16},
                    }
                ],
            }
        )
    )

    assert cooked.media[0].value is media_value
    assert cooked.media[0].metadata == (("height", 16), ("width", 32))
    with pytest.raises(FrozenInstanceError):
        cooked.media[0].metadata = ()


@pytest.mark.parametrize("encoded", [False, True])
def test_generic_cooker_derives_missing_image_dimensions(encoded):
    image = Image.new("RGB", (32, 16))
    if encoded:
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        value = buffer.getvalue()
    else:
        value = image
    cooked = cook_conversation(
        _sample(
            {
                "messages": [
                    {"role": "user", "content": [{"type": "image", "media_index": 0}]}
                ],
                "media": [
                    {"type": "image", "value": value, "metadata": {"source": "test"}}
                ],
            }
        )
    )
    assert cooked.media[0].value is value
    assert dict(cooked.media[0].metadata) == {
        "width": 32,
        "height": 16,
        "source": "test",
    }


def test_generic_cooker_preserves_partial_explicit_dimensions():
    image = Image.new("RGB", (32, 16))
    metadata = {"width": 64}
    cooked = cook_conversation(
        _sample(
            {
                "messages": [{"role": "user", "content": "image"}],
                "media": [{"type": "image", "value": image, "metadata": metadata}],
            }
        )
    )
    assert dict(cooked.media[0].metadata) == {"width": 64, "height": 16}
    assert metadata == {"width": 64}


def test_generic_cooker_resolves_lazy_image_without_replacing_reference():
    class LazyImage:
        def get(self, sample):
            return (Image.new("RGB", (32, 16)),)

    value = LazyImage()
    cooked = cook_conversation(
        _sample(
            {
                "messages": [{"role": "user", "content": "image"}],
                "media": [{"type": "image", "value": value}],
            }
        )
    )
    assert cooked.media[0].value is value
    assert dict(cooked.media[0].metadata) == {"width": 32, "height": 16}


def test_nm4_media_stay_bytes_without_a_cache_until_their_owner_decodes(tmp_path):
    from megatron.energon import NoCachePool

    data = BytesIO()
    Image.new("RGB", (6, 4)).save(data, format="PNG")
    png = data.getvalue()
    value, metadata = nemotron4._primary_media(
        {"__key__": "s", "png": png},
        "png",
        modality="image",
        metadata=(),
        cache=NoCachePool(),
        primary=None,
    )
    assert value.get() is png
    assert dict(metadata)["width"] == 6
    local = tmp_path / "local.png"
    local.write_bytes(png)
    value, metadata, _ = nemotron4._aux_media(
        {"__key__": "s"},
        str(local),
        modality="image",
        cache=NoCachePool(),
        media_source=None,
        media_sources={},
        strip_matched_prefix=False,
        basename_missing_absolute=False,
        allow_local=True,
        derive_missing_metadata=True,
        missing_aux_source_is_error=False,
    )
    assert value.get() == png
    assert dict(metadata)["height"] == 4


def test_nm4_image_metadata_reads_only_the_header():
    data = BytesIO()
    Image.new("RGB", (6, 4)).save(data, format="PNG")
    loaded = Image.open(BytesIO(data.getvalue()))
    loaded.load()
    with patch.object(
        ImageFile.ImageFile, "load", side_effect=AssertionError("decoded")
    ):
        header = nemotron4._derived_media_metadata("image", data.getvalue())
    assert header == nemotron4._derived_media_metadata("image", loaded)
