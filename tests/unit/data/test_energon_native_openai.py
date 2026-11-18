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

"""Regressions for native reasoning and tool-call preservation."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
from transformers import AutoTokenizer, ProcessorMixin

pytestmark = pytest.mark.mcore

pytest.importorskip("megatron.energon")

from nemo_rl.data.energon.multimodal.cookers.native_openai import (
    cook_native_openai_messages_jsonl,
)
from nemo_rl.data.energon.multimodal.cookers.nemotron4 import (
    _apply_last_assistant_mask,
)
from nemo_rl.data.energon.multimodal.task_encoders.generic_sft import (
    HFMultimodalSFTProcessorAdapter,
    _normalize_messages,
)
from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_multimodal import (
    _render_omni_messages,
)
from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_visual import (
    _tokenize_nemotron_sample,
)
from nemo_rl.data.energon.multimodal.task_encoders.nemotron_visual import (
    _tokenize_nemotron_sample as _legacy_tokenize_nemotron_sample,
)
from nemo_rl.data.energon.multimodal.types import MediaRef


def test_native_cooker_preserves_tool_trajectory_and_reasoning():
    payload = {
        "tools": [{"type": "function", "function": {"name": "lookup"}}],
        "messages": [
            {"role": "user", "content": "question"},
            {
                "role": "assistant",
                "content": None,
                "reasoning_content": "consult the tool",
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": '{"key":"value"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call-1", "content": "result"},
            {"role": "assistant", "content": "answer<|im_end|>\n"},
        ],
    }
    original = deepcopy(payload)
    cooked = cook_native_openai_messages_jsonl(
        {
            "__key__": "native-0",
            "__restore_key__": ("native-0",),
            "__subflavors__": {},
            "__sources__": (),
            "json": payload,
        }
    )
    assert payload == original
    assert cooked.tools == payload["tools"]
    assert cooked.messages[1]["content"] == ""
    assert cooked.messages[1]["reasoning_content"] == "consult the tool"
    assert cooked.messages[1]["tool_calls"][0]["function"]["arguments"] == {
        "key": "value"
    }
    assert cooked.messages[2] == payload["messages"][2]
    assert cooked.messages[3] == original["messages"][3]


@pytest.mark.parametrize("arguments", ["[1,2]", '"text"', "not-json"])
def test_native_cooker_rejects_nonobject_arguments(arguments):
    sample = {
        "__key__": "bad-0",
        "__restore_key__": ("bad-0",),
        "__subflavors__": {},
        "__sources__": (),
        "json": {
            "messages": [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "function": {"name": "lookup", "arguments": arguments},
                        }
                    ],
                }
            ]
        },
    }
    with pytest.raises((ValueError, json.JSONDecodeError)):
        cook_native_openai_messages_jsonl(sample)


@pytest.mark.parametrize(
    "call_metadata,response_metadata",
    [
        ({}, {}),
        ({}, {"tool_call_id": "response-id"}),
        ({"id": "call-id"}, {}),
        ({"id": "call-id"}, {"tool_call_id": "different-id"}),
    ],
)
def test_n4_text_ignores_tool_ids_and_preserves_order(
    call_metadata: dict, response_metadata: dict
) -> None:
    payload = {
        "train_turns_mask": [0, 0, 0, 1],
        "messages": [
            {"role": "user", "content": "question"},
            {
                "role": "assistant",
                "reasoning_content": "first reasoning",
                "tool_calls": [
                    {
                        **call_metadata,
                        "function": {"name": "lookup", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "content": "result", **response_metadata},
            {"role": "assistant", "content": "answer"},
        ],
    }
    original = deepcopy(payload)
    cooked = cook_native_openai_messages_jsonl(
        {
            "__key__": "missing-ids",
            "__restore_key__": ("missing-ids",),
            "__subflavors__": {},
            "__sources__": (),
            "json": payload,
        }
    )
    assert payload == original
    call = cooked.messages[1]["tool_calls"][0]
    assert {k: v for k, v in call.items() if k != "function"} == call_metadata
    assert cooked.messages[2] == original["messages"][2]
    assert cooked.messages[1]["reasoning_content"] == "first reasoning"
    assert [message.get("train_on_message") for message in cooked.messages] == [
        None,
        False,
        None,
        True,
    ]
    assert "loss_mask_mode" not in cooked.__subflavors__

    rendered, media = _render_omni_messages(
        cooked,
        temporal_patch_size=1,
        prompt_format="processor_chat_template",
        thinking_trace_format="ultra",
        relax_thinking_trace_check=True,
    )
    assert not media
    assert [m["role"] for m in rendered] == ["user", "assistant", "tool", "assistant"]
    assert rendered[2]["content"] == [{"type": "text", "text": "result"}]
    assert rendered[1]["tool_calls"] == cooked.messages[1]["tool_calls"]
    assert payload == original

    # The shared default, other formats, and attached-media path stay strict.
    with pytest.raises(ValueError, match="string id|dangling tool result id"):
        _normalize_messages(cooked)
    with pytest.raises(ValueError, match="string id|dangling tool result id"):
        _render_omni_messages(
            cooked,
            temporal_patch_size=1,
            prompt_format="nemotron6-moe",
            thinking_trace_format="ultra",
            relax_thinking_trace_check=True,
        )
    cooked.media.append(MediaRef(modality="image", value="unused-image"))
    with pytest.raises(ValueError, match="string id|dangling tool result id"):
        _render_omni_messages(
            cooked,
            temporal_patch_size=1,
            prompt_format="processor_chat_template",
            thinking_trace_format="ultra",
            relax_thinking_trace_check=True,
        )


def crude(messages):
    return {
        "__key__": "test",
        "__restore_key__": ("test",),
        "__sources__": (),
        "__subflavors__": {},
        "json": {"messages": messages},
    }


@pytest.mark.parametrize("call", [None, 3, "bad", [], {"function": None}])
def test_malformed_tool_call_is_value_error(call):
    with pytest.raises(ValueError, match="tool calls"):
        cook_native_openai_messages_jsonl(
            crude([{"role": "assistant", "content": "", "tool_calls": [call]}])
        )


@pytest.mark.parametrize("calls", ["", 3, {}, False])
def test_tool_calls_must_be_list(calls):
    with pytest.raises(ValueError, match="tool_calls must be a list"):
        cook_native_openai_messages_jsonl(
            crude([{"role": "assistant", "content": "", "tool_calls": calls}])
        )


def test_flat_tool_call_arguments_are_normalized():
    sample = cook_native_openai_messages_jsonl(
        crude(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"name": "lookup", "arguments": '{"x": 1}'}],
                }
            ]
        )
    )
    assert sample.messages[0]["tool_calls"] == [
        {"name": "lookup", "arguments": {"x": 1}}
    ]


def test_generic_text_stays_strict_and_native_cooker_can_opt_into_strict():
    from nemo_rl.data.energon.multimodal.cookers.generic import cook_conversation

    row = crude(
        [
            {"role": "user", "content": "Q"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "lookup", "arguments": {}}}],
            },
            {"role": "tool", "content": "R"},
        ]
    )
    for sample in [
        cook_conversation(row),
        cook_native_openai_messages_jsonl(row, validate_tool_ids=True),
    ]:
        assert sample.validate_tool_ids
        with pytest.raises(ValueError, match="string id"):
            _render_omni_messages(
                sample,
                temporal_patch_size=1,
                prompt_format="processor_chat_template",
                thinking_trace_format="ultra",
                relax_thinking_trace_check=True,
            )


def test_native_text_cooker_rejects_media_parts():
    with pytest.raises(ValueError, match="text-only parts"):
        cook_native_openai_messages_jsonl(
            crude(
                [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": "https://example.invalid/image.png"
                                },
                            }
                        ],
                    }
                ]
            )
        )


@pytest.mark.parametrize(
    "labels",
    [
        {},
        {"enable_thinking": False},
        {"enable_thinking": True},
        {"reasoning_effort": "medium"},
        {"reasoning_effort": "high"},
        {"reasoning_effort": "max"},
    ],
)
def test_native_cooker_preserves_row_thinking_labels(labels):
    payload = {
        "messages": [
            {"role": "user", "content": "Q"},
            {"role": "assistant", "content": "A"},
        ],
        **labels,
    }
    original = deepcopy(payload)
    sample = cook_native_openai_messages_jsonl(
        {
            "__key__": "mixed-source-row",
            "__restore_key__": ("test",),
            "__sources__": (),
            "__subflavors__": {"reasoning_effort": "high"},
            "json": payload,
        }
    )
    assert sample.enable_thinking is labels.get("enable_thinking")
    assert sample.reasoning_effort == labels.get("reasoning_effort")
    assert sample.__subflavors__ == {"reasoning_effort": "high"}
    assert payload == original


def test_native_cooker_leaves_unmasked_rows_unchanged():
    cooked = cook_native_openai_messages_jsonl(
        crude(
            [
                {"role": "user", "content": "Q1"},
                {"role": "assistant", "content": "A1"},
                {"role": "user", "content": "Q2"},
                {"role": "assistant", "content": "A2"},
            ]
        )
    )
    assert all("train_on_message" not in message for message in cooked.messages)


@pytest.mark.parametrize(
    ("mask", "match"),
    [
        ([0, 1], "one flag per message"),
        ("0001", "one flag per message"),
        ([1, 0, 1, 0], "selects no assistant turn"),
        (["0", "0", "0", "1"], "flags must be 0, 1"),
        (["0", "0", "0", "false"], "flags must be 0, 1"),
        ([0, 0, 0, 2], "flags must be 0, 1"),
        ([0, 0, 0, 1.0], "flags must be 0, 1"),
        ([0, None, 0, 1], "flags must be 0, 1"),
    ],
)
def test_native_cooker_rejects_invalid_train_turns_mask(mask, match):
    sample = crude(
        [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "A1"},
            {"role": "user", "content": "Q2"},
            {"role": "assistant", "content": "A2"},
        ]
    )
    sample["json"]["train_turns_mask"] = mask
    with pytest.raises(ValueError, match=match):
        cook_native_openai_messages_jsonl(sample)


@pytest.mark.parametrize(
    ("mask", "expected"),
    [
        ([0, 1, 0, 0, 0, 0], [None, True, None, False, None, False]),
        ([0, 0, 0, 1, 0, 0], [None, False, None, True, None, False]),
        ([0, 1, 0, 0, 0, 1], [None, True, None, False, None, True]),
    ],
)
def test_native_cooker_maps_intermediate_turns(mask, expected):
    sample = crude(
        [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "A1", "reasoning_content": "R1"},
            {"role": "user", "content": "Q2"},
            {"role": "assistant", "content": "A2", "reasoning_content": "R2"},
            {"role": "user", "content": "Q3"},
            {"role": "assistant", "content": "A3"},
        ]
    )
    sample["json"]["train_turns_mask"] = mask
    cooked = cook_native_openai_messages_jsonl(sample)
    assert [m.get("train_on_message") for m in cooked.messages] == expected


class _TemplateProcessor(ProcessorMixin):
    """Render with HF's processor path and the local V7 tokenizer assets."""

    attributes = ["tokenizer"]
    tokenizer_class = "PreTrainedTokenizerBase"

    def __init__(self, tokenizer):
        super().__init__(tokenizer=tokenizer, chat_template=tokenizer.chat_template)
        self.tokenizer = tokenizer


@pytest.fixture(scope="module")
def v7_tokenizer():
    path = Path(__file__).parent / "assets" / "n4_forge_v7"
    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    assert tokenizer.chat_template
    return tokenizer


# One distinctive string per assistant turn, in order.
_TURN_TEXT = ("lookup_alpha", "answer_bravo", "answer_charlie")


def _agentic_row(mask, subflavors=None):
    sample = crude(
        [
            {"role": "user", "content": "question_one"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {"name": "lookup_alpha", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "content": "tool_result_delta"},
            {"role": "assistant", "content": "answer_bravo"},
            {"role": "user", "content": "question_two"},
            {"role": "assistant", "content": "answer_charlie"},
        ]
    )
    if mask is not None:
        sample["json"]["train_turns_mask"] = mask
    if subflavors is not None:
        sample["__subflavors__"] = subflavors
    return sample


@pytest.mark.parametrize(
    ("mask", "subflavors", "trained"),
    [
        (None, None, (True, True, True)),
        ([0, 1, 0, 0, 0, 0], None, (True, False, False)),
        ([0, 0, 0, 1, 0, 1], None, (False, True, True)),
        ([0, 0, 0, 0, 0, 1], None, (False, False, True)),
        (
            [0, 1, 0, 0, 0, 0],
            {"train_only_on_last_assistant_turn": False},
            (True, False, False),
        ),
        (None, {"train_only_on_last_assistant_turn": True}, (False, False, True)),
    ],
)
def test_native_train_turns_mask_selects_supervised_tokens(
    v7_tokenizer, mask, subflavors, trained
):
    """The N4 encoder supervises exactly the assistant turns the row selects."""
    cooked = cook_native_openai_messages_jsonl(_agentic_row(mask, subflavors))
    messages, media = _render_omni_messages(
        cooked,
        temporal_patch_size=1,
        prompt_format="processor_chat_template",
        thinking_trace_format="ultra",
        relax_thinking_trace_check=True,
    )
    assert not media
    log = _tokenize_nemotron_sample(
        cooked,
        messages,
        processor=_TemplateProcessor(v7_tokenizer),
        prompt_format="processor_chat_template",
        image_token_id=v7_tokenizer.convert_tokens_to_ids("<image>"),
    )[0]
    supervised = v7_tokenizer.decode(
        log["token_ids"][log["token_loss_mask"].bool()].tolist()
    )
    for text, expected in zip(_TURN_TEXT, trained):
        assert (text in supervised) is expected, (text, supervised)
    for text in ("question_one", "tool_result_delta", "question_two"):
        assert text not in supervised, (text, supervised)


def test_native_mask_rejects_last_turn_only_source():
    with pytest.raises(ValueError, match="conflicts with train_only_on_last"):
        cook_native_openai_messages_jsonl(
            _agentic_row(
                [0, 1, 0, 0, 0, 0], {"train_only_on_last_assistant_turn": True}
            )
        )


def test_legacy_nemotron_encoder_rejects_native_turn_mask():
    """The legacy encoder must not drop a row mask without an error."""
    cooked = cook_native_openai_messages_jsonl(_agentic_row([0, 1, 0, 0, 0, 0]))
    with pytest.raises(ValueError, match="explicit_assistant_turns"):
        _legacy_tokenize_nemotron_sample(
            cooked,
            deepcopy(cooked.messages),
            processor=None,
            prompt_format="nemotron6-moe",
        )


def test_generic_sft_encoder_rejects_native_turn_mask(v7_tokenizer):
    """generic_sft ignores train_on_message, so it must reject a row mask."""
    cooked = cook_native_openai_messages_jsonl(_agentic_row([0, 1, 0, 0, 0, 0]))
    adapter = HFMultimodalSFTProcessorAdapter(
        processor=_TemplateProcessor(v7_tokenizer),
        max_sequence_length=4096,
        add_bos=False,
        add_eos=False,
        add_generation_prompt=False,
    )
    with pytest.raises(ValueError, match="generic_sft task encoder"):
        adapter.encode(cooked)


def _last_turn_only_sample():
    """A row as the last-assistant-only cookers leave it: train_on_message set."""
    row = _agentic_row(None, {"train_only_on_last_assistant_turn": True})
    cooked = cook_native_openai_messages_jsonl(row)
    _apply_last_assistant_mask(row, cooked.messages)
    assert [
        message["train_on_message"]
        for message in cooked.messages
        if message["role"] == "assistant"
    ] == [False, False, True]
    return cooked


def test_n4_encoder_keeps_last_turn_only_masking(v7_tokenizer):
    """The per-turn trigger must skip last-assistant-only rows."""
    cooked = _last_turn_only_sample()
    messages, _ = _render_omni_messages(
        cooked,
        temporal_patch_size=1,
        prompt_format="processor_chat_template",
        thinking_trace_format="ultra",
        relax_thinking_trace_check=True,
    )
    log = _tokenize_nemotron_sample(
        cooked,
        messages,
        processor=_TemplateProcessor(v7_tokenizer),
        prompt_format="processor_chat_template",
        image_token_id=v7_tokenizer.convert_tokens_to_ids("<image>"),
    )[0]
    supervised = v7_tokenizer.decode(
        log["token_ids"][log["token_loss_mask"].bool()].tolist()
    )
    for text, expected in zip(_TURN_TEXT, (False, False, True)):
        assert (text in supervised) is expected, (text, supervised)


def test_legacy_encoder_does_not_reject_last_turn_only_rows():
    """The legacy per-turn guard must not fire for last-assistant-only rows."""
    cooked = _last_turn_only_sample()
    try:
        _legacy_tokenize_nemotron_sample(
            cooked,
            deepcopy(cooked.messages),
            processor=None,
            prompt_format="nemotron6-moe",
        )
    except Exception as error:  # Later steps need a real processor.
        assert "explicit_assistant_turns" not in str(error), error
