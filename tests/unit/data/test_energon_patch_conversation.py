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

"""Tests for the patch_conversation subflavor (inline-tag rows rendered like structured rows)."""

import json
import logging
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("megatron.energon")

pytestmark = pytest.mark.mcore

import torch
from transformers import AutoTokenizer, ProcessorMixin

from nemo_rl.data.energon.multimodal.cookers.nemotron4 import (
    EXPLICIT_ASSISTANT_LOSS_COOK,
    EXPLICIT_ASSISTANT_LOSS_FIELD,
    EXPLICIT_ASSISTANT_LOSS_MODE,
    cook_general_conversations_jsonl,
    cook_general_conversations_jsonl_explicit_loss_v1,
    cook_general_conversations_webdataset,
)
from nemo_rl.data.energon.multimodal.task_encoders import (
    nemotron4_multimodal,
    nemotron4_patch_conversation,
    nemotron4_tokenization,
    nemotron4_visual,
)
from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_multimodal import (
    Nemotron4MultiModalTaskEncoder,
    _render_omni_messages,
)
from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_patch_conversation import (
    PatchConversationConfigError,
    PatchConversationError,
    patch_conversation_messages,
    patch_system_turn,
)
from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_visual import (
    _render_compact_messages,
    _tokenize_nemotron_sample,
)
from nemo_rl.data.energon.multimodal.types import CanonicalSFTSample, MediaRef

_ASSETS = Path(__file__).parent / "assets"

_EFFORT = (
    "The system is called with `reasoning_effort=high`, where `reasoning_effort` "
    "indicates how thorough to reason in your thinking trace (excluding the "
    "response) and possible values are `medium`, `high`, and `max`."
)
_HEADER = "# Tools\n\nYou have access to the following functions:\n\n"
_TOOL = {
    "type": "function",
    "function": {
        "name": "click",
        "description": "Click a point.",
        "parameters": {
            "type": "object",
            "properties": {
                "x": {"type": "integer", "description": "Column."},
                "y": {"type": "integer"},
            },
            "required": ["x", "y"],
        },
    },
}
# V7's render of [_TOOL].
_TOOLS_XML = (
    "<tools>\n<function>\n<name>click</name>\n<description>Click a point.</description>"
    "\n<parameters>\n<parameter>\n<name>x</name>\n<type>integer</type>"
    "\n<description>Column.</description>\n</parameter>\n<parameter>\n<name>y</name>"
    '\n<type>integer</type>\n</parameter>\n<required>["x", "y"]</required>'
    "\n</parameters>\n</function>\n</tools>"
)
# The same schema as a raw Qwen3-Coder jinja render writes it.
_RAW_JINJA_TOOLS_XML = _TOOLS_XML.replace(
    "<type>integer</type>\n</parameter>", "<type>integer</type>\n\n</parameter>"
).replace("</parameter>\n<required>", "</parameter>\n  \n<required>")
# Tool descriptions that quote tags, and a schema with scalar extra keys as
# V7 writes it (tojson) and as Qwen3-Coder / Nemotron 3 write it (|string).
_QUOTING_TOOLS_XML = _TOOLS_XML.replace(
    "Click a point.", "Wraps output in <tools>...</tools> tags."
)
_BLANK_DESCRIPTION_TOOLS_XML = _TOOLS_XML.replace(
    "Click a point.", "Example output:\n\n</function> is literal text here."
)
_JSON_LITERAL_TOOLS_XML = (
    _TOOLS_XML.replace(
        "<type>integer</type>\n</parameter>",
        "<type>integer</type>\n<default>null</default>\n<nullable>true</nullable>\n</parameter>",
    )
    .replace(
        "</parameters>\n</function>",
        "</parameters>\n<strict>false</strict>\n</function>",
    )
    .replace("<description>Column.</description>", "<description>True</description>")
)
_PY_LITERAL_TOOLS_XML = (
    _JSON_LITERAL_TOOLS_XML.replace("<default>null<", "<default>None<")
    .replace("<nullable>true<", "<nullable>True<")
    .replace("<strict>false<", "<strict>False<")
)
_QWEN_REMINDER = (
    "If you choose to call a function ONLY reply in the following format with NO "
    "suffix:\n\n<tool_call>\n<function=example_function_name>\n"
    "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n</function>\n"
    "</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the "
    "specified format\n</IMPORTANT>"
)
_KIMI_PROSE = (
    "Use exactly the function names above.\n# Tool-call format\nOne call per turn."
)
_CALL = (
    "<tool_call>\n<function=click>\n<parameter=x>\n10\n</parameter>\n"
    "<parameter=y>\n20\n</parameter>\n</function>\n</tool_call>"
)


# Visual token IDs: the image token, its end token and its break token. Their
# spellings are read from the reduced tokenizer: <nemo:img>, <nemo:/img> and
# <nemo:img_break> in the V7 bundle, <image>, </img> and <image_break> in older
# copies. The patch does not depend on them: NeMo-RL passes media to the
# template as text placeholders and splices these IDs itself.
_IMAGE_ID, _IMAGE_END_ID, _IMAGE_BREAK_ID = 18, 19, 20
# How the V7 template writes an image part.
_V7_IMAGE = "<nemo:img>"


class _TemplateProcessor(ProcessorMixin):
    """HF's processor renderer over the reduced N4 tokenizer."""

    attributes = ["tokenizer"]
    tokenizer_class = "PreTrainedTokenizerBase"

    def __init__(self, tokenizer):
        super().__init__(tokenizer=tokenizer, chat_template=tokenizer.chat_template)
        self.tokenizer = tokenizer
        # As the V7 processor_config.json: the image token and its end and
        # break tokens are the processor's, by spelling.
        self.image_token, self.image_end_token, self.image_break_token = (
            tokenizer.convert_ids_to_tokens([_IMAGE_ID, _IMAGE_END_ID, _IMAGE_BREAK_ID])
        )
        self.image_token_id = tokenizer.convert_tokens_to_ids(self.image_token)


@pytest.fixture(scope="module")
def processor() -> _TemplateProcessor:
    tokenizer = AutoTokenizer.from_pretrained(
        _ASSETS / "n4_forge_v7", local_files_only=True
    )
    # The patch targets the current Forge V7 template (assets/n4_v7_train).
    tokenizer.chat_template = (
        _ASSETS / "n4_v7_train" / "chat_template.jinja"
    ).read_text()
    processor = _TemplateProcessor(tokenizer)
    assert [
        tokenizer.convert_tokens_to_ids(token)
        for token in (
            processor.image_token,
            processor.image_end_token,
            processor.image_break_token,
        )
    ] == [_IMAGE_ID, _IMAGE_END_ID, _IMAGE_BREAK_ID]
    return processor


def _as_v7_image_parts(processor, rendered: str) -> str:
    """Write each pre-expansion image (image token, end token) as V7 writes an image part."""
    return rendered.replace(
        processor.image_token + processor.image_end_token, _V7_IMAGE
    )


def _native_cooker():
    """The native OpenAI messages cooker; the tests that need it skip without it."""
    return pytest.importorskip(
        "nemo_rl.data.energon.multimodal.cookers.native_openai",
        reason="needs the native OpenAI messages cooker (cookers/native_openai.py)",
    ).cook_native_openai_messages_jsonl


def _assert_images_end_with_the_end_token(ids: torch.Tensor, images: int) -> None:
    """Each image token is followed by the image end token; no break token before expansion."""
    ids_list = ids.tolist()
    starts = [i for i, token in enumerate(ids_list) if token == _IMAGE_ID]
    assert len(starts) == images
    assert ids_list.count(_IMAGE_END_ID) == images
    assert all(ids_list[i + 1] == _IMAGE_END_ID for i in starts)
    assert _IMAGE_BREAK_ID not in ids_list


def _sample(
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    media: int = 0,
    patch: object = True,
) -> CanonicalSFTSample:
    subflavors = {} if patch is None else {"patch_conversation": patch}
    return CanonicalSFTSample(
        __key__="row",
        __restore_key__=("row",),
        __subflavors__=subflavors,
        __sources__=(),
        messages=deepcopy(messages),
        media=[
            MediaRef(modality="image", value=f"/img/{index}.png")
            for index in range(media)
        ],
        tools=deepcopy(tools),
    )


def _image(index: int) -> dict[str, Any]:
    return {"type": "image", "media_index": index}


def _text(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def _encode(
    sample: CanonicalSFTSample, processor, render=_render_omni_messages
) -> tuple[torch.Tensor, torch.Tensor]:
    messages, _ = render(
        sample,
        temporal_patch_size=1,
        prompt_format="processor_chat_template",
        thinking_trace_format="ultra",
        relax_thinking_trace_check=True,
    )
    log = _tokenize_nemotron_sample(
        sample,
        messages,
        processor=processor,
        prompt_format="processor_chat_template",
        image_token_id=processor.image_token_id,
    )[0]
    return log["token_ids"], log["token_loss_mask"]


def _patched_text(role: str, text: str) -> str:
    messages = [{"role": role, "content": [_text(text)]}]
    patch_conversation_messages(messages)
    return "".join(part["text"] for part in messages[0]["content"])


# --------------------------------------------------------------------- rules 1-3


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("<think>\nR\n</think>\nA", "<think>R</think>A"),
        ("<think>\nR\n</think>\n\n\nA\n", "<think>R</think>A"),
        ("<think> R </think>A", "<think>R</think>A"),
        ("<think>\n\n</think>\nA", "<think></think>A"),
        ("\nA\n\n", "A"),
        ("A", "A"),
        # Whitespace before the think block is not part of the turn.
        ("\n<think>\nR\n</think>\nA", "<think>R</think>A"),
        (" <think>R</think> A ", "<think>R</think>A"),
        # As the structured reference (content.strip()), the first line's
        # indentation goes; later lines keep theirs.
        (
            "<think>\nR\n</think>\n    x = 1\n    y = 2\n",
            "<think>R</think>x = 1\n    y = 2",
        ),
        # Only the leading think block is reasoning; inner whitespace stays.
        ("<think>\nstep 1\n\nstep 2\n</think>\nA", "<think>step 1\n\nstep 2</think>A"),
    ],
)
def test_rule1_thinking_whitespace(before, after):
    assert _patched_text("assistant", before) == after


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (f"<think>\nR\n</think>\n{_CALL}\n", f"<think>R</think>{_CALL}"),
        (
            f"<think>\nR\n</think>\nAction:\nclick X\n\n{_CALL}\n\n{_CALL}\n",
            f"<think>R</think>Action:\nclick X{_CALL}{_CALL}",
        ),
        (f"\n{_CALL}", _CALL),
        # Tool-call text in the reasoning is reasoning; the template never parses it.
        (
            f"<think>\nR {_CALL}\n</think>\n\n{_CALL}",
            f"<think>R {_CALL}</think>{_CALL}",
        ),
        # The call body is kept byte for byte.
        (
            "<tool_call>\n<function=f>\n<parameter=k>\n a \n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=f>\n<parameter=k>\n a \n</parameter>\n</function>\n</tool_call>",
        ),
    ],
)
def test_rule2_tool_call_whitespace(before, after):
    assert _patched_text("assistant", before) == after


# The shape of the kimi_tool_calls_sft_v1_root00 rows (D8), and V7's render of it.
_KIMI_CALL = (
    "<tool_call>\n<function=image_zoom_in_tool>\n"
    "<parameter=bbox_2d>[260, 610, 330, 660]</parameter>\n"
    "<parameter=factor>4</parameter>\n"
    "<parameter=label>Entrance arrow near panda</parameter>\n"
    "</function>\n</tool_call>"
)
_KIMI_CALL_V7 = (
    "<tool_call>\n<function=image_zoom_in_tool>\n"
    "<parameter=bbox_2d>\n[260, 610, 330, 660]\n</parameter>\n"
    "<parameter=factor>\n4\n</parameter>\n"
    "<parameter=label>\nEntrance arrow near panda\n</parameter>\n"
    "</function>\n</tool_call>"
)


def _call(body: str) -> str:
    return f"<tool_call>\n<function=f>\n{body}\n</function>\n</tool_call>"


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (f"Let me zoom in.{_KIMI_CALL}", f"Let me zoom in.{_KIMI_CALL_V7}"),
        (
            _call("<parameter=k>\nv</parameter>"),
            _call("<parameter=k>\nv\n</parameter>"),
        ),
        (
            _call("<parameter=k>a\nb</parameter>"),
            _call("<parameter=k>\na\nb\n</parameter>"),
        ),
        (_call("<parameter=k></parameter>"), _call("<parameter=k>\n\n</parameter>")),
        # Parameter text in the reasoning is reasoning; only calls are rewritten.
        (
            f"<think>\nR <parameter=k>v</parameter>\n</think>\n{_KIMI_CALL}",
            f"<think>R <parameter=k>v</parameter></think>{_KIMI_CALL_V7}",
        ),
    ],
    ids=["kimi_row", "no_trailing_newline", "multiline_value", "empty", "reasoning"],
)
def test_rule2_parameters_get_v7_newlines(before, after):
    assert _patched_text("assistant", before) == after


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (
            "<tool_response>ok</tool_response>",
            "<tool_response>\nok\n</tool_response>\n",
        ),
        (
            "<tool_response>\nok\n</tool_response>\n",
            "<tool_response>\nok\n</tool_response>\n",
        ),
        (
            "<tool_response>\na\n\n</tool_response>\n\n<tool_response>b</tool_response>\n",
            "<tool_response>\na\n\n</tool_response>\n<tool_response>\nb\n</tool_response>\n",
        ),
        # Empty output: V7 still writes a newline on each side.
        ("<tool_response></tool_response>", "<tool_response>\n\n</tool_response>\n"),
        ("<tool_response>\n</tool_response>", "<tool_response>\n\n</tool_response>\n"),
        # Role tool opens the turn directly with the block.
        (
            "\n<tool_response>a</tool_response>",
            "<tool_response>\na\n</tool_response>\n",
        ),
        # Not made only of responses: a user turn, left as it is.
        (
            "See <tool_response>ok</tool_response>",
            "See <tool_response>ok</tool_response>",
        ),
        # Think tags in user text are prose.
        ("After </think>, answer.\n", "After </think>, answer.\n"),
    ],
)
def test_rule3_tool_response_turns(before, after):
    assert _patched_text("user", before) == after


def test_rules_keep_media_in_place():
    image = {"type": "image", "image": "ref"}
    messages = [
        {
            "role": "user",
            "content": [_text("<tool_response>"), image, _text("</tool_response>")],
        },
        {"role": "assistant", "content": [_text("\n"), image, _text(" Done.\n")]},
    ]
    patch_conversation_messages(messages)
    assert messages[0]["content"] == [
        _text("<tool_response>\n"),
        image,
        _text("\n</tool_response>\n"),
    ]
    assert messages[0]["content"][1] is image
    assert messages[1]["content"] == [image, _text(" Done.")]


def test_rule3_merges_adjacent_tool_response_turns():
    image = {"type": "image", "image": "ref"}
    calls = {"role": "assistant", "content": [_text(_CALL)]}
    messages = [
        {"role": "user", "content": [_text("Go.")]},
        calls,
        {"role": "user", "content": [_text("<tool_response>a</tool_response>")]},
        {
            "role": "user",
            "content": [_text("\n<tool_response>\n"), image, _text("</tool_response>")],
        },
        {"role": "user", "content": [_text("<tool_response>c</tool_response>")]},
        # A normal user turn is never merged with a tool-response turn.
        {"role": "user", "content": [_text("Now close it.")]},
        {"role": "user", "content": [_text("<tool_response>d</tool_response>")]},
        {"role": "assistant", "content": [_text("Done.")]},
    ]
    patch_conversation_messages(messages)
    assert [message["role"] for message in messages] == [
        "user",
        "assistant",
        "user",
        "user",
        "user",
        "assistant",
    ]
    assert messages[1] is calls
    assert messages[2]["content"] == [
        _text("<tool_response>\na\n</tool_response>\n<tool_response>\n"),
        image,
        _text("\n</tool_response>\n<tool_response>\nc\n</tool_response>\n"),
    ]
    assert messages[2]["content"][1] is image
    assert messages[3]["content"] == [_text("Now close it.")]
    assert messages[4]["content"] == [_text("<tool_response>\nd\n</tool_response>\n")]


def test_rule3_keeps_mixed_user_turns_apart():
    """A turn with text outside its responses is a user turn, not a tool turn."""
    messages = [
        {"role": "user", "content": [_text("<tool_response>a</tool_response>")]},
        {"role": "user", "content": [_text("See <tool_response>b</tool_response>")]},
        {"role": "user", "content": [_text("<tool_response>c</tool_response>")]},
    ]
    patch_conversation_messages(messages)
    assert len(messages) == 3


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("<think>\nR\n</think>\nA\n</think>\nB", "think_unbalanced"),
        ("<think>R</think><think>S</think>A", "think_multi"),
        ("Plan: <think>R</think>A", "think_not_leading"),
        (
            "<think>R</think><tool_call>\n<function=f>\n</function>\n",
            "tool_call_unbalanced",
        ),
        (f"<tool_call>{_CALL}</tool_call>", "tool_call_unbalanced"),
        (f"{_CALL}\nDone.", "text_after_tool_call"),
        (f"{_CALL} and {_CALL}", "text_after_tool_call"),
    ],
)
def test_ambiguous_rows_drop_with_a_code(text, code, processor):
    sample = _sample(
        [{"role": "user", "content": "Q"}, {"role": "assistant", "content": text}]
    )
    with pytest.raises(PatchConversationError, match=f"^patch:{code}$") as error:
        _encode(sample, processor)
    assert error.value.code == code


def test_drops_are_recorded_by_the_task_encoder(processor, tmp_path, monkeypatch):
    monkeypatch.setenv("NRL_NM4_SAMPLE_DROP_DIR", str(tmp_path))
    sample = _sample(
        [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "<think>A"}]
    )
    adapter = SimpleNamespace(preencode=lambda row: _encode(row, processor))
    encoder = SimpleNamespace(_multimodal_adapter=adapter)
    preencode = Nemotron4MultiModalTaskEncoder.preencode_sample.__wrapped__
    with pytest.raises(PatchConversationError):
        preencode(encoder, sample)
    [record] = [
        json.loads(line)
        for path in tmp_path.glob("*.jsonl")
        for line in path.read_text().splitlines()
    ]
    assert record["stage"] == "preencode"
    assert record["sample_key"] == "row"
    assert record["error_type"] == "PatchConversationError"
    assert record["error"] == "patch:think_unbalanced"


def test_structured_rows_are_not_patched():
    messages = [
        {"role": "user", "content": [_text("<tool_response>ok</tool_response>")]},
        {"role": "assistant", "content": [_text("\nA\n")], "reasoning_content": "R"},
        {"role": "assistant", "content": [_text("\nB\n")]},
    ]
    for tools in (None, [_TOOL]):
        rows = deepcopy(messages)
        patch_conversation_messages(rows, tools=tools)
        assert rows == messages
    rows = deepcopy(messages[2:])
    patch_conversation_messages(rows, tools=[_TOOL])
    assert rows == messages[2:]


@pytest.mark.parametrize(
    "marker",
    [
        {"role": "tool", "content": [_text("ok")]},
        {
            "role": "assistant",
            "content": [_text("\nA\n")],
            "tool_calls": [
                {"type": "function", "function": {"name": "f", "arguments": "{}"}}
            ],
        },
    ],
    ids=["role_tool", "tool_calls"],
)
def test_each_structure_marker_skips_the_patch(marker):
    messages = [
        {"role": "user", "content": [_text("<tool_response>ok</tool_response>")]},
        marker,
        {"role": "assistant", "content": [_text("\nB\n")]},
    ]
    rows = deepcopy(messages)
    patch_conversation_messages(rows)
    assert rows == messages


# --------------------------------------------------------------------- rules 4-5


def _system(
    content: str, rest: str = "<|im_end|>\n<|im_start|>user\nQ<|im_end|>\n"
) -> str:
    return "<|im_start|>system\n" + content + rest


@pytest.mark.parametrize(
    ("before", "after"),
    [
        # Qwen layout: reminder dropped, effort line before the tools.
        (
            f"P\n\n{_HEADER}{_TOOLS_XML}\n\n{_QWEN_REMINDER}\n\n{_EFFORT}",
            f"P\n\n{_EFFORT}\n\n{_HEADER}{_TOOLS_XML}",
        ),
        # Kimi layout: access line added, prose after the tools moved before them.
        (
            f"P\n\n# Tools\n\n{_TOOLS_XML}\n\n{_KIMI_PROSE}\n\n\n\n{_EFFORT}",
            f"P\n\n{_KIMI_PROSE}\n\n{_EFFORT}\n\n{_HEADER}{_TOOLS_XML}",
        ),
        # No prose: V7 writes no blank line before the effort line.
        (f"{_HEADER}{_TOOLS_XML}\n\n{_EFFORT}", f"{_EFFORT}\n\n{_HEADER}{_TOOLS_XML}"),
        # No thinking: no effort line.
        (f"{_HEADER}{_TOOLS_XML}\n\n{_QWEN_REMINDER}", f"{_HEADER}{_TOOLS_XML}"),
        # Rule 5: raw jinja blank lines inside <tools> collapse.
        (
            f"P\n\n{_HEADER}{_RAW_JINJA_TOOLS_XML}\n\n{_EFFORT}",
            f"P\n\n{_EFFORT}\n\n{_HEADER}{_TOOLS_XML}",
        ),
        # The system prompt keeps its own blank lines and outer whitespace;
        # only the "\n\n" before "# Tools" is the producer's.
        (
            f"Rules:\n\n\nBe brief.\n\n{_HEADER}{_TOOLS_XML}\n\n{_QWEN_REMINDER}\n\n{_EFFORT}",
            f"Rules:\n\n\nBe brief.\n\n{_EFFORT}\n\n{_HEADER}{_TOOLS_XML}",
        ),
        (
            f"  P\n\n\n{_HEADER}{_TOOLS_XML}\n\n{_QWEN_REMINDER}\n\n{_EFFORT}",
            f"  P\n\n\n{_EFFORT}\n\n{_HEADER}{_TOOLS_XML}",
        ),
        (
            f"P\n\n\n{_HEADER}{_TOOLS_XML}\n\n{_QWEN_REMINDER}",
            f"P\n\n\n{_HEADER}{_TOOLS_XML}",
        ),
        # A description that quotes "</tools>" does not end the block.
        (
            f"P\n\n{_HEADER}{_QUOTING_TOOLS_XML}\n\n{_QWEN_REMINDER}\n\n{_EFFORT}",
            f"P\n\n{_EFFORT}\n\n{_HEADER}{_QUOTING_TOOLS_XML}",
        ),
        # Rule 5 only touches blank lines after a tag, not description text.
        (
            f"P\n\n{_HEADER}{_BLANK_DESCRIPTION_TOOLS_XML}\n\n{_EFFORT}",
            f"P\n\n{_EFFORT}\n\n{_HEADER}{_BLANK_DESCRIPTION_TOOLS_XML}",
        ),
        # Rule 5: |string Python literals of schema values become JSON.
        (
            f"P\n\n{_HEADER}{_PY_LITERAL_TOOLS_XML}\n\n{_EFFORT}",
            f"P\n\n{_EFFORT}\n\n{_HEADER}{_JSON_LITERAL_TOOLS_XML}",
        ),
    ],
)
def test_rule4_system_turn(before, after):
    assert patch_system_turn(_system(before)) == (_system(after), "patched")


@pytest.mark.parametrize(
    ("content", "outcome"),
    [
        (f"P\n\n{_EFFORT}", "no_tools"),
        # Prose that only mentions the blank-line pattern outside <tools>.
        ("P\n\n</parameter>", "no_tools"),
        # No "# Tools" header before the block.
        (f"P\n\n{_TOOLS_XML}\n\n{_EFFORT}", "unmatched"),
        # The effort line is not the end of the system turn.
        (f"{_HEADER}{_TOOLS_XML}\n\n{_EFFORT}\n\nMore prose", "unmatched"),
    ],
)
def test_rule4_leaves_other_system_turns_unchanged(content, outcome):
    formatted = _system(content)
    assert patch_system_turn(formatted) == (formatted, outcome)


def test_unmatched_system_turns_are_trained_unpatched_and_recorded(
    processor, tmp_path, monkeypatch, caplog
):
    monkeypatch.setenv("NRL_NM4_SAMPLE_DROP_DIR", str(tmp_path))
    monkeypatch.setattr(nemotron4_patch_conversation, "_warned_unmatched", False)
    row = _vision_row(f"P\n\n{_TOOLS_XML}")
    with caplog.at_level(logging.WARNING, logger=nemotron4_patch_conversation.__name__):
        ids, _ = _encode(_sample(row, media=2), processor)
    assert "left the system turn" in caplog.text
    assert f"P\n\n{_TOOLS_XML}" in processor.tokenizer.decode(ids.tolist())
    [record] = [
        json.loads(line)
        for path in tmp_path.glob("*.jsonl")
        for line in path.read_text().splitlines()
    ]
    assert record["stage"] == "patch_system"
    assert record["error"] == "patch:system_unmatched: row kept"


def test_unmatched_warning_survives_a_dropped_first_row(processor, monkeypatch, caplog):
    monkeypatch.setattr(nemotron4_patch_conversation, "_warned_unmatched", False)
    tokenize = nemotron4_visual.tokenize_nemotron_conversation

    def tokenize_then_drop(*args, **kwargs):
        tokenize(*args, **kwargs)
        raise nemotron4_tokenization.NoTrainableTokensError("dropped after the render")

    row = _vision_row(f"P\n\n{_TOOLS_XML}")
    with caplog.at_level(logging.WARNING, logger=nemotron4_patch_conversation.__name__):
        with monkeypatch.context() as patch:
            patch.setattr(
                nemotron4_visual, "tokenize_nemotron_conversation", tokenize_then_drop
            )
            with pytest.raises(nemotron4_tokenization.NoTrainableTokensError):
                _encode(_sample(row, media=2), processor)
        assert "left the system turn" not in caplog.text
        _encode(_sample(row, media=2), processor)
        assert caplog.text.count("left the system turn") == 1
        _encode(_sample(row, media=2), processor)
    assert caplog.text.count("left the system turn") == 1


def test_rule4_ignores_tools_outside_the_system_turn():
    formatted = _system(
        "", f"<|im_end|>\n<|im_start|>user\n{_HEADER}{_TOOLS_XML}<|im_end|>\n"
    )
    assert patch_system_turn(formatted) == (formatted, "no_tools")


# --------------------------------------------------------------------- V7 parity


def _vision_row(system: str) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": [_text(system)]},
        {"role": "user", "content": [_image(0), _text("Open the menu.")]},
        {
            "role": "assistant",
            "content": [
                _text(
                    f"<think>\nThe menu is top left.\n</think>\n\nI will click it.\n{_CALL}\n"
                )
            ],
        },
        {
            "role": "user",
            "content": [
                _text("<tool_response>\n"),
                _image(1),
                _text("</tool_response>"),
            ],
        },
        {
            "role": "assistant",
            "content": [_text("<think>\nDone.\n</think>\nIt is open.\n")],
        },
    ]


def _structured_row(system: str) -> list[dict[str, Any]]:
    call = {"name": "click", "arguments": {"x": 10, "y": 20}}
    return [
        *([{"role": "system", "content": system}] if system else []),
        {"role": "user", "content": [_image(0), _text("Open the menu.")]},
        {
            "role": "assistant",
            "reasoning_content": "The menu is top left.",
            "content": "I will click it.",
            "tool_calls": [{"id": "call_1", "type": "function", "function": call}],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": [_image(1)]},
        {"role": "assistant", "reasoning_content": "Done.", "content": "It is open."},
    ]


@pytest.mark.parametrize(
    ("vision_system", "structured_system"),
    [
        (
            f"You are a GUI agent.\n\n{_HEADER}{_TOOLS_XML}\n\n{_QWEN_REMINDER}",
            "You are a GUI agent.",
        ),
        (f"# Tools\n\n{_TOOLS_XML}\n\n{_KIMI_PROSE}\n", _KIMI_PROSE),
        (f"{_HEADER}{_RAW_JINJA_TOOLS_XML}", ""),
    ],
    ids=["qwen", "kimi", "raw_jinja"],
)
def test_patched_vision_row_matches_the_structured_row(
    processor, vision_system, structured_system
):
    patched = _sample(_vision_row(vision_system), media=2)
    structured = _sample(_structured_row(structured_system), tools=[_TOOL], media=2)
    ids, mask = _encode(patched, processor)
    expected_ids, expected_mask = _encode(structured, processor)
    assert torch.equal(ids, expected_ids)
    assert torch.equal(mask, expected_mask)
    _assert_images_end_with_the_end_token(ids, images=2)
    assert "</img>" not in _as_v7_image_parts(
        processor, processor.tokenizer.decode(ids.tolist())
    )
    # The flag is what closes the gap.
    legacy_ids, _ = _encode(
        _sample(_vision_row(vision_system), media=2, patch=None), processor
    )
    assert not torch.equal(legacy_ids, expected_ids)


def test_one_line_parameters_match_the_structured_row(processor):
    one_line = _CALL.replace(
        "<parameter=x>\n10\n</parameter>", "<parameter=x>10</parameter>"
    )
    one_line = one_line.replace(
        "<parameter=y>\n20\n</parameter>", "<parameter=y>20</parameter>"
    )
    row = _vision_row(
        f"You are a GUI agent.\n\n{_HEADER}{_TOOLS_XML}\n\n{_QWEN_REMINDER}"
    )
    text = row[2]["content"][0]["text"]
    assert _CALL in text and one_line != _CALL
    row[2]["content"][0]["text"] = text.replace(_CALL, one_line)
    ids, mask = _encode(_sample(row, media=2), processor)
    structured = _sample(
        _structured_row("You are a GUI agent."), tools=[_TOOL], media=2
    )
    expected_ids, expected_mask = _encode(structured, processor)
    assert torch.equal(ids, expected_ids)
    assert torch.equal(mask, expected_mask)


@pytest.mark.parametrize(
    ("vision_system", "structured_system"),
    [
        (
            f"You are a GUI agent.\n\n{_HEADER}{_TOOLS_XML}\n\n{_QWEN_REMINDER}",
            "You are a GUI agent.",
        ),
        (f"# Tools\n\n{_TOOLS_XML}\n\n{_KIMI_PROSE}\n", _KIMI_PROSE),
        (f"{_HEADER}{_RAW_JINJA_TOOLS_XML}", ""),
    ],
    ids=["qwen", "kimi", "raw_jinja"],
)
def test_patched_vision_row_matches_the_v7_render_of_image_parts(
    processor, vision_system, structured_system
):
    """The text equals V7's own render of the structured row with image parts.

    V7 writes each image part as <nemo:img> inline. The V7 processor expands it
    into rows that end with the image end token; NeMo-RL's pre-expansion form
    is the pair (image token, image end token), with no other "</img>" text.
    """
    ids, _ = _encode(_sample(_vision_row(vision_system), media=2), processor)
    _assert_images_end_with_the_end_token(ids, images=2)
    rendered = processor.tokenizer.decode(ids.tolist())
    structured = _structured_row(structured_system)
    for message in structured:
        if isinstance(message["content"], list):
            message["content"] = [
                {"type": "image"} if part["type"] == "image" else part
                for part in message["content"]
            ]
    expected = processor.tokenizer.apply_chat_template(
        structured, tools=[_TOOL], tokenize=False, truncate_history_thinking=False
    )
    assert _as_v7_image_parts(processor, rendered) == expected


def test_images_after_text_render_inline_as_v7(processor):
    """Two images after text: no newline before them and no <image N> labels."""
    content = [_text("Compare."), _image(0), _image(1), _text("Which?")]
    ids, _ = _encode(
        _sample(
            [
                {"role": "user", "content": content},
                {"role": "assistant", "content": "<think>\nR\n</think>\nLeft.\n"},
            ],
            media=2,
        ),
        processor,
    )
    _assert_images_end_with_the_end_token(ids, images=2)
    rendered = processor.tokenizer.decode(ids.tolist())
    expected = processor.tokenizer.apply_chat_template(
        [
            {
                "role": "user",
                "content": [
                    {"type": "image"} if p["type"] == "image" else p for p in content
                ],
            },
            {"role": "assistant", "reasoning_content": "R", "content": "Left."},
        ],
        tokenize=False,
        truncate_history_thinking=False,
    )
    assert "Compare.<nemo:img><nemo:img>Which?" in expected
    assert _as_v7_image_parts(processor, rendered) == expected


def _v7_tools_xml(processor, tools: list[dict[str, Any]]) -> str:
    rendered = processor.tokenizer.apply_chat_template(
        [{"role": "user", "content": "Q"}],
        tools=tools,
        tokenize=False,
        enable_thinking=False,
    )
    return rendered[rendered.index("<tools>") : rendered.rindex("</tools>") + 8]


@pytest.mark.parametrize(
    "system",
    ["Rules:\n\n\nBe brief.", "  Indented.\n", "You are a bot.\n\n"],
)
@pytest.mark.parametrize("thinking", [True, False])
def test_patched_system_turn_matches_v7_for_edge_case_prompts_and_schemas(
    processor, system, thinking
):
    """Prompt whitespace, quoted tags and Python literals as Nemotron 3 writes them."""
    tool = deepcopy(_TOOL)
    function = tool["function"]
    function["description"] = (
        "Wraps output in <tools>...</tools> tags.\n\n</function> is text."
    )
    function["strict"] = True
    function["parameters"]["additionalProperties"] = False
    function["parameters"]["properties"]["y"]["default"] = None
    xml = _v7_tools_xml(processor, [tool])
    assert "<strict>true</strict>" in xml and "<default>null</default>" in xml
    legacy_xml = (
        xml.replace("<strict>true<", "<strict>True<")
        .replace("<additionalProperties>false<", "<additionalProperties>False<")
        .replace("<default>null<", "<default>None<")
    )
    # Nemotron 3 / Qwen3-Coder: prompt, "\n\n", tools, reminder.
    legacy_system = f"{system}\n\n{_HEADER}{legacy_xml}\n\n{_QWEN_REMINDER}"
    user = {"role": "user", "content": "Q"}
    rendered = processor.tokenizer.apply_chat_template(
        [{"role": "system", "content": legacy_system}, user],
        tokenize=False,
        enable_thinking=thinking,
    )
    expected = processor.tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, user],
        tools=[tool],
        tokenize=False,
        enable_thinking=thinking,
    )
    assert patch_system_turn(rendered) == (expected, "patched")


@pytest.mark.parametrize(
    ("response", "content"),
    [
        ("<tool_response></tool_response>", ""),
        ("<tool_response>\n</tool_response>", ""),
        ("\n<tool_response>\nok</tool_response>\n", "ok"),
    ],
)
def test_tool_responses_match_role_tool(processor, response, content):
    vision = _vision_row(f"{_HEADER}{_TOOLS_XML}")
    vision[3]["content"] = [_text(response)]
    structured = _structured_row("")
    structured[2]["content"] = [_text(content)] if content else ""
    patched = _encode(_sample(vision, media=1), processor)
    expected = _encode(_sample(structured, tools=[_TOOL], media=1), processor)
    for left, right in zip(patched, expected):
        assert torch.equal(left, right)


def test_compact_renderer_patches_too(processor):
    row = _vision_row(f"{_HEADER}{_TOOLS_XML}\n\n{_QWEN_REMINDER}")
    patched = _encode(_sample(row, media=2), processor, _render_compact_messages)
    expected = _encode(
        _sample(_structured_row(""), tools=[_TOOL], media=2),
        processor,
        _render_compact_messages,
    )
    for left, right in zip(patched, expected):
        assert torch.equal(left, right)


def _tool_trajectory(
    responses: int, *, images: bool
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """An inline row with `responses` adjacent tool-response user turns and its structured form."""
    call = {"name": "click", "arguments": {"x": 10, "y": 20}}
    inline = [
        {"role": "system", "content": [_text(f"{_HEADER}{_TOOLS_XML}")]},
        {"role": "user", "content": [_image(0), _text("Open the menus.")]},
        {
            "role": "assistant",
            "content": [
                _text("<think>\nR\n</think>\n\n" + "\n".join([_CALL] * responses))
            ],
        },
    ]
    structured = [
        {"role": "user", "content": [_image(0), _text("Open the menus.")]},
        {
            "role": "assistant",
            "reasoning_content": "R",
            "content": "",
            "tool_calls": [
                {"id": f"call_{index}", "type": "function", "function": call}
                for index in range(responses)
            ],
        },
    ]
    for index in range(responses):
        if images:
            inline_content = [
                _text(f"<tool_response>\nMenu {index}:\n"),
                _image(index + 1),
                _text("</tool_response>"),
            ]
            content = [_text(f"Menu {index}:\n"), _image(index + 1)]
        else:
            inline_content = [_text(f"\n<tool_response>menu {index}</tool_response>\n")]
            content = f"menu {index}"
        inline.append({"role": "user", "content": inline_content})
        structured.append(
            {"role": "tool", "tool_call_id": f"call_{index}", "content": content}
        )
    inline.append(
        {"role": "assistant", "content": [_text("<think>\nS\n</think>\nOpen.\n")]}
    )
    structured.append(
        {"role": "assistant", "reasoning_content": "S", "content": "Open."}
    )
    return inline, structured, 1 + (responses if images else 0)


@pytest.mark.parametrize("render", [_render_omni_messages, _render_compact_messages])
@pytest.mark.parametrize("images", [False, True], ids=["text", "images"])
@pytest.mark.parametrize("responses", [2, 3])
def test_adjacent_tool_responses_match_consecutive_role_tool(
    processor, responses, images, render
):
    inline, structured, media = _tool_trajectory(responses, images=images)
    ids, mask = _encode(_sample(inline, media=media), processor, render)
    expected_ids, expected_mask = _encode(
        _sample(structured, tools=[_TOOL], media=media), processor, render
    )
    assert torch.equal(ids, expected_ids)
    assert torch.equal(mask, expected_mask)
    _assert_images_end_with_the_end_token(ids, images=media)
    # One user turn holds every response, as V7 renders role tool messages.
    rendered = processor.tokenizer.decode(ids.tolist())
    assert rendered.count("<|im_start|>user\n") == 2
    assert rendered.count("<tool_response>\n") == responses


def test_tool_response_then_user_turn_stays_two_turns(processor):
    inline, structured, media = _tool_trajectory(1, images=True)
    inline.insert(-1, {"role": "user", "content": [_text("Now close it.")]})
    structured.insert(-1, {"role": "user", "content": "Now close it."})
    ids, mask = _encode(_sample(inline, media=media), processor)
    expected_ids, expected_mask = _encode(
        _sample(structured, tools=[_TOOL], media=media), processor
    )
    assert torch.equal(ids, expected_ids)
    assert torch.equal(mask, expected_mask)
    rendered = processor.tokenizer.decode(ids.tolist())
    assert rendered.count("<|im_start|>user\n") == 3


def _native_row(messages: list[dict[str, Any]], **fields: Any) -> CanonicalSFTSample:
    return _native_cooker()(
        {
            "__key__": "row",
            "__restore_key__": ("row",),
            "__subflavors__": {"patch_conversation": True},
            "__sources__": (),
            "json": {"messages": messages, **fields},
        }
    )


def test_merged_tool_responses_keep_the_train_turns_mask(processor):
    """Merging user turns does not move which assistant turns are trained."""
    arguments = '{"x": 10, "y": 20}'
    inline = [
        {"role": "system", "content": f"{_HEADER}{_TOOLS_XML}"},
        {"role": "user", "content": "Click twice."},
        {"role": "assistant", "content": f"<think>\nA\n</think>\n{_CALL}\n{_CALL}"},
        {"role": "user", "content": "<tool_response>one</tool_response>"},
        {"role": "user", "content": "<tool_response>two</tool_response>"},
        {"role": "assistant", "content": f"<think>\nB\n</think>\n{_CALL}"},
        {"role": "user", "content": "<tool_response>three</tool_response>"},
        {"role": "assistant", "content": "<think>\nC\n</think>\nDone."},
    ]
    call = {"type": "function", "function": {"name": "click", "arguments": arguments}}
    structured = [
        {"role": "user", "content": "Click twice."},
        {
            "role": "assistant",
            "reasoning_content": "A",
            "content": "",
            "tool_calls": [{"id": "c1", **call}, {"id": "c2", **call}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "one"},
        {"role": "tool", "tool_call_id": "c2", "content": "two"},
        {
            "role": "assistant",
            "reasoning_content": "B",
            "content": "",
            "tool_calls": [{"id": "c3", **call}],
        },
        {"role": "tool", "tool_call_id": "c3", "content": "three"},
        {"role": "assistant", "reasoning_content": "C", "content": "Done."},
    ]
    # Train the first and last assistant turns, not the middle one.
    inline_mask = [0, 0, 1, 0, 0, 0, 0, 1]
    structured_mask = [0, 1, 0, 0, 0, 0, 1]
    ids, mask = _encode(_native_row(inline, train_turns_mask=inline_mask), processor)
    expected_ids, expected_mask = _encode(
        _native_row(structured, tools=[_TOOL], train_turns_mask=structured_mask),
        processor,
    )
    assert torch.equal(ids, expected_ids)
    assert torch.equal(mask, expected_mask)
    # The mask is applied: training every turn trains more tokens.
    _, all_turns = _encode(_native_row(inline), processor)
    _, expected_all_turns = _encode(_native_row(structured, tools=[_TOOL]), processor)
    assert torch.equal(all_turns, expected_all_turns)
    assert int(all_turns.sum()) > int(mask.sum())
    trained = processor.tokenizer.decode(ids[mask.bool()].tolist())
    assert "A</think>" in trained and "C</think>" in trained
    assert "B</think>" not in trained


def test_real_cookers_give_the_native_openai_tokens(processor):
    """A ShareGPT row through the legacy cooker equals its native OpenAI form."""
    cook_native_openai_messages_jsonl = _native_cooker()
    subflavors = {"patch_conversation": True}
    legacy = cook_general_conversations_jsonl(
        {
            "__key__": "row",
            "__restore_key__": ("row",),
            "__subflavors__": subflavors,
            "__sources__": (),
            "json": {
                "conversations": [
                    {
                        "from": "system",
                        "value": f"P\n\n{_HEADER}{_TOOLS_XML}\n\n{_QWEN_REMINDER}",
                    },
                    {"from": "human", "value": "Click."},
                    {"from": "gpt", "value": f"<think>\nR\n</think>\n\n{_CALL}\n"},
                    {
                        "from": "human",
                        "value": "<tool_response>clicked</tool_response>",
                    },
                    {"from": "gpt", "value": "\nDone.\n"},
                ]
            },
        }
    )
    native = cook_native_openai_messages_jsonl(
        {
            "__key__": "row",
            "__restore_key__": ("row",),
            "__subflavors__": subflavors,
            "__sources__": (),
            "json": {
                "messages": [
                    {"role": "system", "content": "P"},
                    {"role": "user", "content": "Click."},
                    {
                        "role": "assistant",
                        "reasoning_content": "R",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {
                                    "name": "click",
                                    "arguments": '{"x": 10, "y": 20}',
                                },
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "c1", "content": "clicked"},
                    {"role": "assistant", "content": "Done."},
                ],
                "tools": [_TOOL],
            },
        }
    )
    for left, right in zip(_encode(legacy, processor), _encode(native, processor)):
        assert torch.equal(left, right)


def test_rows_without_tools_match_the_structured_row(processor):
    patched = _sample(
        [
            {"role": "user", "content": [_image(0), _text("Q")]},
            {"role": "assistant", "content": [_text("\nA\n")]},
        ],
        media=1,
    )
    structured = _sample(
        [
            {"role": "user", "content": [_image(0), _text("Q")]},
            {"role": "assistant", "content": "A"},
        ],
        media=1,
        patch=None,
    )
    for left, right in zip(_encode(patched, processor), _encode(structured, processor)):
        assert torch.equal(left, right)


# --------------------------------------------------------------------- general cookers


def _general_row(
    cooker, turns: list[tuple[str, str]], *, patch: object = True
) -> CanonicalSFTSample:
    """Cook ShareGPT (sender, value) turns; each <image> tag is a new image."""
    subflavors: dict[str, Any] = {} if patch is None else {"patch_conversation": patch}
    conversations = [{"from": sender, "value": value} for sender, value in turns]
    if cooker is cook_general_conversations_jsonl_explicit_loss_v1:
        subflavors.update(
            cook=EXPLICIT_ASSISTANT_LOSS_COOK,
            loss_mask_mode=EXPLICIT_ASSISTANT_LOSS_MODE,
            assistant_loss_mask_field=EXPLICIT_ASSISTANT_LOSS_FIELD,
        )
        for turn in conversations:
            if turn["from"] == "gpt":
                turn["loss"] = True
    images = sum(value.count("<image>") for _, value in turns)
    return cooker(
        {
            "__key__": "row",
            "__restore_key__": ("row",),
            "__subflavors__": subflavors,
            "__sources__": (),
            "json": {
                "image": [{"value": f"/img/{index}.png"} for index in range(images)],
                "conversations": conversations,
            },
        }
    )


_GENERAL_COOKERS = pytest.mark.parametrize(
    "cooker",
    [
        cook_general_conversations_jsonl,
        cook_general_conversations_webdataset,
        cook_general_conversations_jsonl_explicit_loss_v1,
    ],
    ids=["jsonl", "webdataset", "explicit_loss"],
)


@_GENERAL_COOKERS
@pytest.mark.parametrize(
    ("value", "flag_on", "flag_off"),
    [
        ("<image>", [_image(0)], [_image(0), _text(" ")]),
        (
            "<image>\n<image>\nQ",
            [_image(0), _text("\n"), _image(1), _text("\nQ")],
            [_image(0), _image(1), _text("\nQ")],
        ),
        (
            "Q\n<image>\n",
            [_text("Q\n"), _image(0), _text("\n")],
            [_text("Q\n"), _image(0)],
        ),
        ("\n<image>Q", [_text("\n"), _image(0), _text("Q")], [_image(0), _text("Q")]),
        (
            "<image> <image>",
            [_image(0), _text(" "), _image(1)],
            [_image(0), _image(1), _text(" ")],
        ),
        # Empty pieces are dropped with or without the flag.
        ("<image>Q<image>", [_image(0), _text("Q"), _image(1)], None),
        ("", [], [_text(" ")]),
    ],
    ids=[
        "media_only",
        "newline_between_images",
        "newline_around_image",
        "newline_before_image",
        "space_only",
        "no_whitespace",
        "empty",
    ],
)
def test_general_cookers_keep_whitespace_with_the_flag(
    cooker, value, flag_on, flag_off
):
    """With the flag, the text around media tags is kept as written."""
    turns = [("human", value), ("gpt", "A")]
    assert _general_row(cooker, turns).messages[0]["content"] == flag_on
    # Without the flag the cooker keeps its historical output.
    for patch in (None, False):
        cooked = _general_row(cooker, turns, patch=patch)
        assert cooked.messages[0]["content"] == (flag_off or flag_on)
        assert cooked.messages[1]["content"] == [_text("A")]


@pytest.mark.parametrize("value", ["true", 1, None])
def test_general_cookers_check_the_flag(value):
    with pytest.raises(PatchConversationConfigError, match="must be a boolean"):
        cook_general_conversations_jsonl(
            {
                "__key__": "row",
                "__restore_key__": ("row",),
                "__subflavors__": {"patch_conversation": value},
                "__sources__": (),
                "json": {
                    "conversations": [
                        {"from": "human", "value": "Q"},
                        {"from": "gpt", "value": "A"},
                    ]
                },
            }
        )


@_GENERAL_COOKERS
def test_general_cookers_match_v7_around_media(processor, cooker):
    """A media-only turn and newlines between images render as V7 renders the parts."""
    turns = [
        ("human", "<image>"),
        ("gpt", "A"),
        ("human", "<image>\n<image>\nQ"),
        ("gpt", "B"),
    ]
    parts = [
        {"role": "user", "content": [_image(0)]},
        {"role": "assistant", "content": [_text("A")]},
        {
            "role": "user",
            "content": [_image(1), _text("\n"), _image(2), _text("\nQ")],
        },
        {"role": "assistant", "content": [_text("B")]},
    ]
    ids, mask = _encode(_general_row(cooker, turns), processor)
    expected_ids, expected_mask = _encode(
        _sample(parts, media=3, patch=None), processor
    )
    assert torch.equal(ids, expected_ids)
    assert torch.equal(mask, expected_mask)
    _assert_images_end_with_the_end_token(ids, images=3)
    tokenizer = processor.tokenizer
    assert tokenizer.decode(ids[mask.bool()].tolist()) == "A<|im_end|>B<|im_end|>"
    expected = tokenizer.apply_chat_template(
        [
            {
                "role": message["role"],
                "content": [
                    {"type": "image"} if part["type"] == "image" else part
                    for part in message["content"]
                ],
            }
            for message in parts
        ],
        tokenize=False,
        truncate_history_thinking=False,
    )
    rendered = _as_v7_image_parts(processor, tokenizer.decode(ids.tolist()))
    for turn in (
        "<|im_start|>user\n<nemo:img><|im_end|>\n",
        "<|im_start|>user\n<nemo:img>\n<nemo:img>\nQ<|im_end|>\n",
    ):
        assert turn in expected and turn in rendered
    # Without the flag the cooker adds a space and drops the newline.
    legacy_ids, legacy_mask = _encode(
        _general_row(cooker, turns, patch=None), processor
    )
    assert not torch.equal(legacy_ids, expected_ids)
    assert torch.equal(ids[mask.bool()], legacy_ids[legacy_mask.bool()])


# --------------------------------------------------------------------- flag


@pytest.mark.parametrize("patch", [None, False])
def test_flag_off_never_patches(processor, monkeypatch, patch):
    def fail(*args, **kwargs):
        raise AssertionError("patched with the flag off")

    monkeypatch.setattr(nemotron4_multimodal, "patch_conversation_messages", fail)
    monkeypatch.setattr(nemotron4_visual, "patch_conversation_messages", fail)
    monkeypatch.setattr(nemotron4_visual, "patch_system_turn", fail)
    row = _vision_row(f"P\n\n{_HEADER}{_TOOLS_XML}\n\n{_QWEN_REMINDER}")
    ids, mask = _encode(_sample(row, media=2, patch=patch), processor)
    unset_ids, unset_mask = _encode(_sample(row, media=2, patch=None), processor)
    assert torch.equal(ids, unset_ids) and torch.equal(mask, unset_mask)


def test_flag_on_leaves_structured_rows_unchanged(processor):
    row = _structured_row("You are a GUI agent.")
    # Whitespace that rules 1-3 would remove from an inline row.
    row[2]["content"] = "\nI will click it.\n"
    row.append({"role": "user", "content": "<tool_response>x</tool_response>"})
    row.append({"role": "assistant", "content": "\nB\n"})
    on = _encode(_sample(row, tools=[_TOOL], media=2), processor)
    off = _encode(_sample(row, tools=[_TOOL], media=2, patch=None), processor)
    for left, right in zip(on, off):
        assert torch.equal(left, right)


@pytest.mark.parametrize("value", ["true", 1, None])
def test_flag_must_be_a_boolean(processor, value):
    sample = _sample(
        [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}]
    )
    sample.__subflavors__["patch_conversation"] = value
    with pytest.raises(PatchConversationConfigError, match="must be a boolean"):
        _encode(sample, processor)


def test_flag_requires_the_processor_chat_template():
    sample = _sample(
        [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}]
    )
    with pytest.raises(PatchConversationConfigError, match="processor_chat_template"):
        _render_omni_messages(
            sample,
            temporal_patch_size=1,
            prompt_format="nemotron6-moe",
            thinking_trace_format="ultra",
            relax_thinking_trace_check=True,
        )
    assert (
        nemotron4_patch_conversation.PATCH_CONVERSATION_SUBFLAVOR
        == "patch_conversation"
    )


def test_flag_rejects_skip_chat_template():
    sample = _sample(
        [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}]
    )
    sample.__subflavors__["skip_chat_template"] = True
    with pytest.raises(PatchConversationConfigError, match="skip_chat_template"):
        _render_omni_messages(
            sample,
            temporal_patch_size=1,
            prompt_format="processor_chat_template",
            thinking_trace_format="ultra",
            relax_thinking_trace_check=True,
        )
