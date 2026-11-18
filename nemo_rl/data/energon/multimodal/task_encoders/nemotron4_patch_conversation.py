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

r"""The ``patch_conversation`` subflavor: inline-tag rows rendered as V7 renders structure.

Many vision sources store Qwen / Nemotron 3 chat markup as plain text:
``<think>`` blocks and ``<tool_call>`` XML in assistant turns,
``<tool_response>`` blocks in user turns, and the tools XML inside the system
prompt. The nemotron_4_v7 template copies that text verbatim, so these rows
train other whitespace and another system layout than the structured rows
(``reasoning_content``, ``tool_calls``, ``tools``, role ``tool``) that the text
data, Forge and inference use. With ``patch_conversation: true`` on a source,
the task encoder rewrites the bytes of such rows so that the V7 render equals
the render of the equivalent structured row:

1. Thinking: an assistant turn ``\s*<think>\s*R\s*</think>\s*A\s*`` becomes
   ``<think>R</think>A``; a turn without a think block is stripped.
2. Tool calls: whitespace before each ``<tool_call>`` of the answer is removed,
   and inside a call each ``<parameter=K>V</parameter>`` gets V7's newlines,
   ``<parameter=K>\nV\n</parameter>``, where the value has none.
3. Tool responses: a user turn made only of ``<tool_response>`` blocks is
   rebuilt as V7 renders role ``tool`` messages: each block becomes
   ``<tool_response>\n`` + its content without one leading and one trailing
   newline + ``\n</tool_response>\n``. A run of adjacent such user turns
   becomes one user turn, its blocks and media in order, as V7 renders
   consecutive role ``tool`` messages in one user turn. A tool-response turn
   is never merged with another user turn.
4. System turn (on the rendered text): the Qwen "If you choose to call a
   function ... </IMPORTANT>" reminder is dropped, the "You have access to the
   following functions" line is added where missing, prose after ``</tools>``
   moves before the tools, and the effort line moves before ``# Tools``. The
   system prompt before ``# Tools`` is kept byte for byte, without the one
   blank line that Qwen3-Coder and Nemotron 3 write before ``# Tools``.
5. Inside that ``<tools>`` block, blank lines between a tag and a closing or
   schema tag (raw Qwen3-Coder jinja output) collapse to one newline, and the
   Python literals ``True``, ``False`` and ``None`` that those templates write
   for scalar schema values (``|string``) become ``true``, ``false`` and
   ``null``, as V7 writes them (``tojson``). Names, types and descriptions are
   not touched.

Rules 1-3 change cooked messages before the template; rules 4-5 change the
rendered system turn, which is never trained. Rows that already carry
structure (``tools``, ``reasoning_content``, ``tool_calls`` or role ``tool``)
are left as they are. Ambiguous rows raise ``PatchConversationError``
(``patch:<code>``) and are dropped. A system turn with ``<tools>`` in a shape
rule 4 does not know is kept as it is and reported (``report_unmatched_system_turn``).

The general Nemotron cookers (``general_conversations_*``) read the flag too:
with it, they keep the text around media tags as written, whitespace
included, and add no " " to a turn without text, so a turn renders as V7
renders its source string.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from typing import Any

from megatron.energon.errors import FatalSampleError

from nemo_rl.data.energon.multimodal.nemotron4_diagnostics import record_sample_drop

logger = logging.getLogger(__name__)

PATCH_CONVERSATION_SUBFLAVOR = "patch_conversation"

# Media parts are replaced by U+E000 (Private Use Area) while the rules run.
# The rules only remove whitespace or insert newlines, so the k-th stand-in is
# still the k-th media part afterwards. It is a stand-in local to this module:
# the media parts are back in place before the renderer writes its own
# placeholders, so it is never rendered. A message whose text already contains
# U+E000 is left unpatched.
_MEDIA = "\ue000"

_SPACE_BEFORE_CALL = re.compile(r"\s+<tool_call>")
_CALL = re.compile(r"<tool_call>(?:(?!</?tool_call>).)*</tool_call>", re.DOTALL)
_PARAMETER = re.compile(r"<parameter=([^>\n]*)>(.*?)</parameter>", re.DOTALL)
_RESPONSE = re.compile(r"<tool_response>(.*?)</tool_response>", re.DOTALL)

# Exact strings of the nemotron_4_v7 template.
_SYSTEM_HEAD = "<|im_start|>system\n"
_TURN_END = "<|im_end|>"
_EFFORT = re.compile(
    r"The system is called with `reasoning_effort=(?:medium|high|max)`, where "
    r"`reasoning_effort` indicates how thorough to reason in your thinking trace "
    r"\(excluding the response\) and possible values are `medium`, `high`, and "
    r"`max`\."
)
_TOOLS_HEADER = "# Tools\n\nYou have access to the following functions:\n\n"
# The block ends at the last "\n</tools>" that ends a line: templates write
# the closing tag on its own line, and a tool description may quote
# "</tools>" as text.
_TOOLS = re.compile(
    r"# Tools\n\n(?:You have access to the following functions:\n\n)?"
    r"(<tools>.*\n</tools>)(?=\n|\Z)",
    re.DOTALL,
)
_QWEN_REMINDER = re.compile(
    r"\n*If you choose to call a function ONLY reply in the following format with "
    r"NO suffix:.*?</IMPORTANT>\n*",
    re.DOTALL,
)
# V7 writes every key of the tools XML on its own line; raw jinja renders of
# the same schema leave blank lines between a tag and these tags. Text inside
# a description does not end with ">" before such a line, so it is kept.
_TOOLS_BLANK_LINE = re.compile(
    r"(?<=>)\n\s*\n(?=</parameter>|</parameters>|</function>|<required>|<\$schema>"
    r"|<additionalProperties>)"
)
# A schema value written by `|string` as a whole Python literal, on its own
# line. Names, types and descriptions are text, never JSON values.
_TOOLS_PY_LITERAL = re.compile(
    r"(?<=\n)<(?!(?:name|type|description)>)([^<>\s/]+)>(True|False|None)</\1>(?=\n)"
)
_JSON_LITERAL = {"True": "true", "False": "false", "None": "null"}

# Set once this process has logged an unmatched system turn.
_warned_unmatched = False


class PatchConversationError(ValueError):
    """A row the patch cannot rewrite unambiguously; the message starts with ``patch:<code>``."""

    def __init__(self, code: str, detail: object = None) -> None:
        message = f"patch:{code}" if detail is None else f"patch:{code}: {detail}"
        super().__init__(message[:500])
        self.code = code


class PatchConversationConfigError(FatalSampleError):
    """A source configuration error; Energon stops instead of skipping rows."""


def patch_conversation_flag(subflavors: Mapping[str, Any] | None) -> bool:
    """Read the source's ``patch_conversation`` subflavor (a boolean, default false)."""
    enabled = (subflavors or {}).get(PATCH_CONVERSATION_SUBFLAVOR, False)
    if type(enabled) is not bool:
        raise PatchConversationConfigError(
            f"The {PATCH_CONVERSATION_SUBFLAVOR} subflavor must be a boolean, "
            f"got {enabled!r}."
        )
    return enabled


def patch_conversation_enabled(
    subflavors: Mapping[str, Any], *, prompt_format: str
) -> bool:
    """Read the flag and check that the encoder can apply it."""
    enabled = patch_conversation_flag(subflavors)
    if enabled and (
        prompt_format != "processor_chat_template"
        or subflavors.get("skip_chat_template", False)
    ):
        raise PatchConversationConfigError(
            f"{PATCH_CONVERSATION_SUBFLAVOR} requires prompt_format "
            "processor_chat_template and no skip_chat_template."
        )
    return enabled


def is_structured(messages: list[dict[str, Any]], tools: object) -> bool:
    """Whether a row already uses structured fields; such rows are not patched."""
    return tools is not None or any(
        message.get("role") == "tool"
        or message.get("reasoning_content") is not None
        or message.get("tool_calls")
        for message in messages
    )


def _flatten(content: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]] | None:
    text: list[str] = []
    media: list[dict[str, Any]] = []
    for part in content:
        if part.get("type") == "text":
            value = str(part.get("text", ""))
            if _MEDIA in value:
                return None
            text.append(value)
        else:
            text.append(_MEDIA)
            media.append(part)
    return "".join(text), media


def _unflatten(text: str, media: list[dict[str, Any]]) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = []
    segments = text.split(_MEDIA)
    for index, segment in enumerate(segments):
        if segment:
            content.append({"type": "text", "text": segment})
        if index < len(media):
            content.append(media[index])
    return content


def _patch_assistant(text: str) -> str:
    text = text.strip()
    opens, closes = text.count("<think>"), text.count("</think>")
    if opens != closes:
        raise PatchConversationError("think_unbalanced")
    if opens > 1:
        raise PatchConversationError("think_multi")
    if opens and not text.startswith("<think>"):
        raise PatchConversationError("think_not_leading")
    reasoning, answer = None, text
    if opens:
        # The template never parses the reasoning, so tool-call text in it stays.
        reasoning, answer = text[len("<think>") :].split("</think>", 1)
    if "<tool_call>" in answer or "</tool_call>" in answer:
        calls = list(_CALL.finditer(answer))
        if len(calls) != answer.count("<tool_call>") or len(calls) != answer.count(
            "</tool_call>"
        ):
            raise PatchConversationError("tool_call_unbalanced")
        if _CALL.sub("", answer[calls[0].start() :]).strip():
            raise PatchConversationError("text_after_tool_call")
        answer = _SPACE_BEFORE_CALL.sub("<tool_call>", answer)
        answer = _CALL.sub(
            lambda call: _PARAMETER.sub(_parameter_lines, call.group(0)), answer
        )
    answer = answer.strip()
    return (
        answer if reasoning is None else f"<think>{reasoning.strip()}</think>{answer}"
    )


def _parameter_lines(match: re.Match[str]) -> str:
    r"""V7 writes a tool argument as "<parameter=K>\n" + V + "\n</parameter>"."""
    value = match[2]
    if not value.startswith("\n"):
        value = "\n" + value
    if not value.endswith("\n") or value == "\n":
        value += "\n"
    return f"<parameter={match[1]}>{value}</parameter>"


def _patch_tool_responses(text: str) -> str | None:
    """Rebuild a turn made only of tool responses; None for any other turn."""
    if "<tool_response>" not in text or _RESPONSE.sub("", text).strip():
        return None
    blocks = []
    for match in _RESPONSE.finditer(text):
        content = match.group(1).removeprefix("\n").removesuffix("\n")
        blocks.append(f"<tool_response>\n{content}\n</tool_response>\n")
    return "".join(blocks)


def patch_conversation_messages(
    messages: list[dict[str, Any]], *, tools: object = None
) -> None:
    """Apply rules 1-3 in place to normalized messages (content as parts).

    Rule 3 can merge user turns, so the list may get shorter; it is changed in
    place (``messages[:]``) for the renderers that hold it.

    Raises:
        PatchConversationError: An assistant turn is ambiguous: unbalanced or
            repeated think tags, a think block not at the start, an unclosed or
            nested tool call in the answer, or text after its first tool call.
    """
    if is_structured(messages, tools):
        return
    # Rule 3: only user turns merge, so assistant turns and their flags do not move.
    kept: list[dict[str, Any]] = []
    open_response: tuple[str, list[dict[str, Any]]] | None = None
    for message in messages:
        role = message["role"]
        flat = _flatten(message["content"]) if role in {"assistant", "user"} else None
        response = None
        if flat is not None:
            text, media = flat
            if role == "assistant":
                patched = _patch_assistant(text)
            else:
                response = _patch_tool_responses(text)
                patched = text if response is None else response
            if response is not None and open_response is not None:
                text, media = open_response[0] + response, open_response[1] + media
                kept[-1]["content"] = _unflatten(text, media)
                open_response = (text, media)
                continue
            if patched != text:
                message["content"] = _unflatten(patched, media)
        kept.append(message)
        open_response = None if response is None else (response, media)
    messages[:] = kept


def patch_system_turn(formatted: str) -> tuple[str, str]:
    """Apply rules 4-5 to the system turn of a V7 render; return (text, outcome)."""
    if not formatted.startswith(_SYSTEM_HEAD) or _TURN_END not in formatted:
        return formatted, "no_tools"
    end = formatted.index(_TURN_END)
    system, rest = formatted[len(_SYSTEM_HEAD) : end], formatted[end:]
    if "<tools>" not in system:
        return formatted, "no_tools"
    tools = _TOOLS.search(system)
    if tools is None:
        return formatted, "unmatched"
    # V7 appends the effort line to the system content, after the inline tools.
    effort = _EFFORT.search(system, tools.end())
    if effort is not None and system[effort.end() :]:
        return formatted, "unmatched"
    effort_line = "" if effort is None else effort.group(0)
    # The system prompt is the text before "# Tools", without the producer's
    # "\n\n" separator; its own whitespace and blank lines are kept.
    prose = system[: tools.start()].removesuffix("\n\n")
    after = system[tools.end() : effort.start() if effort is not None else None]
    after = _QWEN_REMINDER.sub("\n\n", after, count=1).strip()
    if after:
        prose = f"{prose}\n\n{after}" if prose else after
    block = _TOOLS_BLANK_LINE.sub("\n", tools.group(1))
    block = _TOOLS_PY_LITERAL.sub(
        lambda match: f"<{match[1]}>{_JSON_LITERAL[match[2]]}</{match[1]}>", block
    )
    parts = [prose, effort_line, _TOOLS_HEADER + block]
    return _SYSTEM_HEAD + "\n\n".join(part for part in parts if part) + rest, "patched"


def report_unmatched_system_turn(sample: Any) -> None:
    """Report a system turn that rule 4 left unpatched; the row is still trained.

    The first one of each process is logged; each one is recorded under
    NRL_NM4_SAMPLE_DROP_DIR (stage ``patch_system``) when that is set.
    """
    global _warned_unmatched
    if not _warned_unmatched:
        _warned_unmatched = True
        logger.warning(
            "patch_conversation left the system turn of %r unpatched: its <tools> "
            "block is in an unknown layout. Later ones are only recorded under "
            "NRL_NM4_SAMPLE_DROP_DIR.",
            getattr(sample, "__key__", None),
        )
    record_sample_drop(
        "patch_system", sample, PatchConversationError("system_unmatched", "row kept")
    )


__all__ = [
    "PATCH_CONVERSATION_SUBFLAVOR",
    "PatchConversationConfigError",
    "PatchConversationError",
    "is_structured",
    "patch_conversation_enabled",
    "patch_conversation_flag",
    "patch_conversation_messages",
    "patch_system_turn",
    "report_unmatched_system_turn",
]
