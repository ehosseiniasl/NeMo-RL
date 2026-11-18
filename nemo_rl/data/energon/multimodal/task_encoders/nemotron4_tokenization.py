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

"""Standalone NM4 vocabulary adaptation; legacy NeMo-RL code is untouched."""

from __future__ import annotations

import re
from bisect import bisect_left
from collections.abc import Callable
from typing import Any

import torch

from nemo_rl.data.energon.multimodal.types import CanonicalSFTSample
from nemo_rl.data.energon.startup_optimizations.raw_boundaries import ByteBoundaries
from nemo_rl.data.multimodal_utils import resolve_image_token_id

# SFT's markers also match the published Forge v7 visual token spellings.
# Only attached media may introduce them; encoding splices the processor-owned
# IDs without editing its vocabulary. On the processor_chat_template path,
# legacy image strings and U+E000 are prose.
MM_MARKER = "<nemo:img>"
MM_END_MARKER = "<nemo:/img>"
MM_BREAK_MARKER = "<nemo:img_break>"
RESERVED_MEDIA_TAGS = (MM_MARKER, MM_END_MARKER, MM_BREAK_MARKER, "<so_embedding>")

# Legacy prompt formats (nemotron6-moe, nemotron-h-5p5-reasoning) encode prose
# with tokenizer.encode in _encode_with_marker_splices. That call recognizes
# special tokens, so with a legacy N4 vocabulary a literal "<image>" becomes the
# image token (ID 18) with no attached media. U+E000 was the legacy splice
# marker. These formats keep the rejection they had before the rename. The ID
# count check at the end of tokenize_nemotron_conversation would also drop a
# forged ID 18; this check drops the row earlier and names the tag.
LEGACY_RESERVED_MEDIA_TAGS = ("<image>", "\ue000")

IGNORE_INDEX = -100

_MESSAGE_START_TOKEN_ID = 10
_MESSAGE_END_TOKEN_ID = 11
_TOOL_RESPONSE_TOKEN_ID = 16
_LINE_BREAK_TOKEN_ID = 1010
# Verified against /data/nemotron4/processor. NM4 has one assistant-role
# token, so its header matching and answer-mask offsets differ from N6.
_ASSISTANT_ROLE_TOKEN_IDS = (6291,)
_USER_ROLE_TOKEN_ID = 2837
_NEMOTRON6_TOKENIZER_LAYOUT = {
    (_MESSAGE_START_TOKEN_ID,): "<|im_start|>",
    (_MESSAGE_END_TOKEN_ID,): "<|im_end|>",
    (_TOOL_RESPONSE_TOKEN_ID,): "<tool_response>",
    (_LINE_BREAK_TOKEN_ID,): "\n",
    _ASSISTANT_ROLE_TOKEN_IDS: "assistant",
    (_USER_ROLE_TOKEN_ID,): "user",
}

_NEMOTRON_H_5P5_TEMPLATE = """{% for message in messages %}{% set content = message['content'] %}{% if message['role'] == 'system' %}{{ '<SPECIAL_10>System\n' + content.replace('/think', '').replace('/no_think', '').strip() + '\n' }}{% elif message['role'] == 'user' %}{{ '<SPECIAL_11>User\n' + content.replace('/think', '').replace('/no_think', '').strip() + '\n' }}{% elif message['role'] == 'assistant' %}{{ '<SPECIAL_11>Assistant\n' + content.strip() + '\n<SPECIAL_12>\n' }}{% endif %}{% endfor %}"""


class NoTrainableTokensError(ValueError):
    """Raised when an SFT sample has no labels that contribute to loss."""


def _text_content(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ValueError("Nemotron messages require text content parts.")
    parts: list[str] = []
    for part in content:
        if not isinstance(part, dict) or part.get("type") != "text":
            raise ValueError(
                "Nemotron media must be lowered to text placeholders before "
                "conversation tokenization."
            )
        parts.append(str(part.get("text", "")))
    return "".join(parts)


def _renderable_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not messages:
        raise ValueError("Nemotron tokenization requires a non-empty conversation.")
    return [
        {**message, "role": str(message["role"]), "content": _text_content(message)}
        for message in messages
    ]


def _has_nonempty_thinking_trace(messages: list[dict[str, Any]]) -> bool:
    for message in messages:
        if message["role"] != "assistant":
            continue
        content = message["content"]
        if "<think>" not in content or "</think>" not in content:
            continue
        if content.split("<think>", 1)[1].split("</think>", 1)[0].strip():
            return True
    return False


def _validate_n4_thinking_options(
    enable_thinking: bool | None, reasoning_effort: str | None
) -> None:
    if enable_thinking is not None and type(enable_thinking) is not bool:
        raise ValueError("N4 enable_thinking must be a boolean when provided.")
    if reasoning_effort is not None and (
        not isinstance(reasoning_effort, str)
        or reasoning_effort not in {"medium", "high", "max"}
    ):
        raise ValueError("N4 reasoning_effort must be medium, high, or max.")
    if enable_thinking is False and reasoning_effort is not None:
        raise ValueError("N4 reasoning_effort conflicts with explicit no-thinking.")


def n4_sample_thinking_options(
    sample: CanonicalSFTSample,
) -> tuple[bool | None, str | None]:
    """Resolve row labels over source defaults; never read a run-wide mode.

    A row's explicit no-thinking drops the source effort, while a row's effort
    overrides a source no-thinking default. A row explicitly enabling thinking
    may inherit a source effort. Unlabeled rows use the source labels as a pair.
    """
    source_mode = sample.__subflavors__.get("enable_thinking")
    source_effort = sample.__subflavors__.get("reasoning_effort")
    _validate_n4_thinking_options(source_mode, source_effort)
    _validate_n4_thinking_options(sample.enable_thinking, sample.reasoning_effort)
    if sample.enable_thinking is False or sample.reasoning_effort is not None:
        return sample.enable_thinking, sample.reasoning_effort
    if sample.enable_thinking is True:
        return True, source_effort
    return source_mode, source_effort


def prepare_n4_conversation_thinking(
    messages: list[dict[str, Any]],
    *,
    reasoning_effort: str | None = None,
    enable_thinking: bool | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Select one mode using the reasoning that Forge actually renders.

    Explicit reasoning wins over inline reasoning, including an empty string.
    Only a leading complete inline block is reasoning; quoted tags are prose.
    Explicit conversation mode/effort wins over reasoning detection.
    Without a label or reasoning, canonicalize whitespace-only blocks
    so the no-thinking generation prefix matches without dropping text.
    """
    _validate_n4_thinking_options(enable_thinking, reasoning_effort)
    rendered = _renderable_messages(messages)
    reasoning_by_turn: dict[int, str] = {}
    for index, message in enumerate(rendered):
        if message["role"] != "assistant":
            continue
        reasoning = message.get("reasoning_content")
        if reasoning is not None and not isinstance(reasoning, str):
            raise ValueError("N4 reasoning_content must be text when provided.")
        if not isinstance(reasoning, str):
            content = message["content"]
            if content.startswith("<think>"):
                if "</think>" not in content:
                    raise ValueError(
                        "N4 assistant has an unterminated leading thinking block."
                    )
                reasoning = content[len("<think>") :].split("</think>", 1)[0]
            else:
                reasoning = ""
        reasoning_by_turn[index] = reasoning
    has_reasoning = any(reasoning.strip() for reasoning in reasoning_by_turn.values())
    if enable_thinking is False and has_reasoning:
        raise ValueError(
            "Explicit no-thinking conflicts with assistant reasoning and its generation prefix."
        )
    if enable_thinking is True or reasoning_effort is not None or has_reasoning:
        return rendered, True
    for index in reasoning_by_turn:
        message = rendered[index]
        if isinstance(message.get("reasoning_content"), str):
            message["reasoning_content"] = ""
        elif message["content"].startswith("<think>"):
            message["content"] = (
                "<think></think>" + message["content"].split("</think>", 1)[1]
            )
    return rendered, False


def _native_tool_boundary_mask(messages: list[dict[str, Any]]) -> torch.Tensor:
    boundaries: list[bool] = []
    previous_role: str | None = None
    for message in messages:
        role = message["role"]
        if role == "user":
            boundaries.append(False)
        elif role == "tool" and previous_role != "tool":
            boundaries.append(True)
        previous_role = role
    return torch.tensor(boundaries, dtype=torch.bool)


def _nemotron6_assistant_indices(
    tokens: torch.Tensor,
    *,
    train_only_on_last_assistant_turn: bool,
    has_nonempty_thinking_trace: bool,
    tool_response_as_turn_boundary: bool,
    native_tool_boundaries: torch.Tensor,
) -> torch.Tensor:
    matches = torch.where(
        (tokens[:-1] == _MESSAGE_START_TOKEN_ID)
        & (tokens[1:] == _ASSISTANT_ROLE_TOKEN_IDS[0])
    )[0]
    assistant_indices = matches + 1
    if not train_only_on_last_assistant_turn:
        return assistant_indices

    use_native_boundaries = tool_response_as_turn_boundary and bool(
        native_tool_boundaries.any()
    )
    user_starts = torch.where(
        (tokens[:-1] == _MESSAGE_START_TOKEN_ID) & (tokens[1:] == _USER_ROLE_TOKEN_ID)
    )[0]
    if len(user_starts) == 0:
        if use_native_boundaries:
            raise ValueError("Native tool responses did not render as user boundaries.")
        return assistant_indices

    legacy_tool_responses = torch.zeros_like(user_starts, dtype=torch.bool)
    valid = user_starts + 3 < len(tokens)
    positions = user_starts[valid]
    legacy_tool_responses[valid] = (tokens[positions + 2] == _LINE_BREAK_TOKEN_ID) & (
        tokens[positions + 3] == _TOOL_RESPONSE_TOKEN_ID
    )
    if use_native_boundaries and len(native_tool_boundaries) != len(user_starts):
        raise ValueError("Tool-response roles do not match rendered user boundaries.")
    if not has_nonempty_thinking_trace and not use_native_boundaries:
        return assistant_indices

    boundary_mask = (
        ~legacy_tool_responses
        if has_nonempty_thinking_trace
        else torch.zeros_like(user_starts, dtype=torch.bool)
    )
    if use_native_boundaries:
        boundary_mask |= native_tool_boundaries
    boundary_positions = user_starts[boundary_mask]
    if len(boundary_positions) == 0:
        return assistant_indices
    return assistant_indices[assistant_indices > boundary_positions[-1]]


def _validate_nemotron6_tokenizer(tokenizer: Any) -> None:
    for token_ids, expected in _NEMOTRON6_TOKENIZER_LAYOUT.items():
        actual = tokenizer.decode(list(token_ids), clean_up_tokenization_spaces=False)
        if actual != expected:
            raise ValueError(
                f"Nemotron 6 tokenizer IDs {list(token_ids)} decode to "
                f"{actual!r}, expected {expected!r}."
            )


def reserved_media_tags(prompt_format: str) -> tuple[str, ...]:
    """Return the literal tags that source text may not contain.

    Only processor_chat_template encodes prose with special-token matching
    disabled for visual tags (_encode_processor_text). The legacy formats do
    not, so they also reserve LEGACY_RESERVED_MEDIA_TAGS.
    """
    if prompt_format == "processor_chat_template":
        return RESERVED_MEDIA_TAGS
    return RESERVED_MEDIA_TAGS + LEGACY_RESERVED_MEDIA_TAGS


def validate_text_content(
    text: str,
    *,
    sample_key: Any,
    reserved_tags: tuple[str, ...] = RESERVED_MEDIA_TAGS,
) -> None:
    """Reject source text that would be mistaken for a media placeholder.

    Called on source text before rendering, so it sees what the conversation
    actually said rather than the placeholders the renderer substitutes for
    attached media.

    Raises:
        ValueError: The text carries a reserved marker or a literal media tag.
    """
    for tag in reserved_tags:
        if tag in text:
            raise ValueError(
                f"Nemotron sample {sample_key!r} contains a literal {tag!r} in "
                "text content. Media placeholders may only come from attached "
                "media, because packing cannot reconcile a placeholder that "
                "has no media behind it."
            )


def validate_source_media_tags(
    value: Any, *, sample_key: Any, prompt_format: str
) -> None:
    """Check source messages and tool metadata before inserting media markers."""
    _validate_source_tags(
        value, sample_key=sample_key, reserved_tags=reserved_media_tags(prompt_format)
    )


def _validate_source_tags(
    value: Any, *, sample_key: Any, reserved_tags: tuple[str, ...]
) -> None:
    if isinstance(value, str):
        validate_text_content(value, sample_key=sample_key, reserved_tags=reserved_tags)
    elif isinstance(value, dict):
        for key, item in value.items():
            _validate_source_tags(
                key, sample_key=sample_key, reserved_tags=reserved_tags
            )
            _validate_source_tags(
                item, sample_key=sample_key, reserved_tags=reserved_tags
            )
    elif isinstance(value, (list, tuple)):
        for item in value:
            _validate_source_tags(
                item, sample_key=sample_key, reserved_tags=reserved_tags
            )


def _raw_tokens_and_mask(
    messages: list[dict[str, Any]], tokenizer: Any
) -> tuple[torch.Tensor, torch.Tensor]:
    turns = [message["content"] for message in messages]
    if any(not turn for turn in turns):
        raise ValueError("Nemotron skip-chat-template turns must be non-empty.")
    text = "".join(turns)
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    token_ids = encoded.get("input_ids")
    offsets = encoded.get("offset_mapping")
    if (
        isinstance(token_ids, list)
        and isinstance(offsets, list)
        and len(token_ids) == len(offsets)
        and all(
            isinstance(offset, (tuple, list)) and len(offset) == 2 for offset in offsets
        )
    ):
        boundaries: list[int] = []
        offset = 0
        token_index = 0
        valid_offsets = True
        for turn in turns:
            offset += len(turn)
            while token_index < len(offsets) and int(offsets[token_index][1]) <= offset:
                if int(offsets[token_index][0]) == int(offsets[token_index][1]):
                    valid_offsets = False
                    break
                token_index += 1
            if not valid_offsets or (
                token_index < len(offsets) and int(offsets[token_index][0]) < offset
            ):
                valid_offsets = False
                break
            boundaries.append(token_index)
        valid_offsets = valid_offsets and boundaries[-1] == len(token_ids)
    else:
        valid_offsets = False
        boundaries = []

    if not valid_offsets:
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        boundaries = [
            len(tokenizer.encode("".join(turns[: index + 1]), add_special_tokens=False))
            for index in range(len(turns))
        ]

    tokens = torch.tensor(token_ids, dtype=torch.long)
    mask = torch.zeros_like(tokens)
    start = 0
    for message, end in zip(messages, boundaries, strict=True):
        if message["role"] == "assistant":
            mask[start:end] = 1
        start = end
    return tokens, mask


def _encode_with_marker_splices(
    text: str, tokenizer: Any, *, image_token_id: int
) -> tuple[torch.Tensor, list[int]]:
    """Encode segment-wise, splicing the image token at each marker.

    Placeholder positions are known by construction, so a literal "<image>" --
    or even "<img><image></img>" -- written in prose is never mistaken for a
    media placeholder. Mirrors the reference's _encode_with_markers
    (multimodal_tokenizer.py:560).
    """
    segments = text.split(MM_MARKER)
    ids: list[int] = []
    positions: list[int] = []
    for index, segment in enumerate(segments):
        if segment:
            ids.extend(tokenizer.encode(segment, add_special_tokens=False))
        if index < len(segments) - 1:
            positions.append(len(ids))
            ids.append(image_token_id)
    return torch.tensor(ids, dtype=torch.long), positions


def _token_id(tokenizer: Any, token: str) -> int:
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if not callable(convert):
        raise TypeError("Nemotron tokenizer must expose convert_tokens_to_ids().")
    token_id = convert(token)
    unknown_id = getattr(tokenizer, "unk_token_id", None)
    if (
        isinstance(token_id, bool)
        or not isinstance(token_id, int)
        or token_id < 0
        or token_id == unknown_id
    ):
        raise ValueError(f"Nemotron tokenizer does not define token {token!r}.")
    return token_id


def _processor_image_token_id(processor: Any) -> int:
    """Resolve the checkpoint's visual token id from the processor itself.

    Shares ``resolve_image_token_id`` with the GRPO media split so SFT and GRPO
    cannot disagree about which token the encoder's placeholders are counted
    against. The legacy ``<image>`` literal is gone: the NM4 omni, Pixtral and
    nemotron4 SSA processors all resolve ``image_token_id`` in ``__init__``.
    """
    return resolve_image_token_id(processor, processor.tokenizer)


def _encode_processor_text(
    text: str, tokenizer: Any, *, media_token_ids: set[int]
) -> tuple[list[int], list[tuple[int, int]]]:
    """Encode prose without letting literal visual tags forge media tokens.

    Keep ordinary whole-segment BPE tokenization. Only recognized visual special
    tokens are re-encoded with HF's special-token matching disabled, on that
    literal span alone. Chat/reasoning/tool delimiters retain normal recognition.
    The tokenizer vocabulary and saved assets are never changed.
    """
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    if media_token_ids.isdisjoint(encoded["input_ids"]):
        return encoded["input_ids"], encoded["offset_mapping"]
    ids: list[int] = []
    offsets: list[tuple[int, int]] = []
    for token_id, (start, end) in zip(
        encoded["input_ids"], encoded["offset_mapping"], strict=True
    ):
        if token_id not in media_token_ids:
            ids.append(token_id)
            offsets.append((start, end))
            continue
        ordinary = tokenizer(
            text[start:end],
            add_special_tokens=False,
            return_offsets_mapping=True,
            split_special_tokens=True,
        )
        if any(value in media_token_ids for value in ordinary["input_ids"]):
            raise ValueError(
                "N4 tokenizer cannot encode a literal visual tag as prose."
            )
        ids.extend(ordinary["input_ids"])
        offsets.extend((start + a, start + b) for a, b in ordinary["offset_mapping"])
    return ids, offsets


def _processor_template_tokens_and_mask(
    messages: list[dict[str, Any]],
    processor: Any,
    *,
    train_only_on_last_assistant_turn: bool,
    assistant_turn_loss: list[bool] | None,
    image_token_id: int | None = None,
    tools: list[dict[str, Any]] | None = None,
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
    patch_system: Callable[[str], str] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Render once through the HF processor and mask complete assistant outputs.

    Prefix renders locate supervision in the complete rendered conversation.
    Both character spans and token offsets must agree: template history rewrites and
    BPE merges across a loss boundary are rejected instead of corrupting masks.
    Media are still represented by markers until the existing expansion stage.
    Each image marker must come from a complete synthetic placeholder: the image
    token, then the processor's image_end_token. Expansion keeps this end token
    after the last row, so it never comes from the "</img>" text of
    COMPACT_IMAGE_PLACEHOLDER. A template that rewrites the placeholder leaves a
    bare image token, which is rejected. Break tokens come only from expansion.
    patch_system (set by the patch_conversation subflavor) rewrites the system
    turn of a render. Every render gets it, so the checks below hold for the
    patched text.
    """
    tokenizer = processor.tokenizer
    if image_token_id is None:
        image_token_id = _processor_image_token_id(processor)
    marker_ids = {MM_MARKER: image_token_id}
    for marker, attribute in (
        (MM_END_MARKER, "image_end_token"),
        (MM_BREAK_MARKER, "image_break_token"),
    ):
        spelling = getattr(processor, attribute, None)
        if isinstance(spelling, str):
            marker_ids[marker] = _token_id(tokenizer, spelling)
    kwargs: dict[str, Any] = {"truncate_history_thinking": False}
    if tools is not None:
        kwargs["tools"] = tools
    if enable_thinking is not None:
        kwargs["enable_thinking"] = enable_thinking

    if reasoning_effort is not None:
        kwargs["reasoning_effort"] = reasoning_effort

    def render(history: list[dict[str, Any]], *, generation: bool) -> str:
        formatted = processor.apply_chat_template(
            history or [[]], tokenize=False, add_generation_prompt=generation, **kwargs
        )
        if isinstance(formatted, list) and len(formatted) == 1:
            formatted = formatted[0]
        if not isinstance(formatted, str):
            raise ValueError("Processor chat template must return one conversation.")
        # Lower only synthetic placeholders to internal markers. The encoder
        # inserts their existing processor-owned IDs directly below.
        placeholder = f"<img>{MM_MARKER}</img>"
        if placeholder in formatted:
            if MM_END_MARKER not in marker_ids:
                raise ValueError(
                    "N4 image placeholders require a processor image_end_token."
                )
            formatted = formatted.replace(placeholder, f"{MM_MARKER}{MM_END_MARKER}")
        # Every render, with or without media, gets the same system-turn
        # rewrite, so the prefix and loss-boundary checks below see one text.
        return formatted if patch_system is None else patch_system(formatted)

    formatted = render(messages, generation=False)
    # Tokenize each media-separated segment once. Prefix masks use offsets in
    # this full encoding, avoiding quadratic re-tokenization of long tool traces.
    ids: list[int] = []
    offsets: list[tuple[int, int]] = []
    positions: list[int] = []

    def append_text(start: int, end: int) -> None:
        segment = formatted[start:end]
        if segment:
            segment_ids, segment_offsets = _encode_processor_text(
                segment, tokenizer, media_token_ids=set(marker_ids.values())
            )
            ids.extend(segment_ids)
            offsets.extend((a + start, b + start) for a, b in segment_offsets)

    character_offset = 0
    pattern = "|".join(re.escape(marker) for marker in marker_ids)
    for match in re.finditer(pattern, formatted):
        append_text(character_offset, match.start())
        if match.group() == MM_MARKER:
            positions.append(len(ids))
        ids.append(marker_ids[match.group()])
        offsets.append(match.span())
        character_offset = match.end()
    append_text(character_offset, len(formatted))
    # Every image token needs its image_end_token right after it (see docstring).
    end_id = marker_ids.get(MM_END_MARKER)
    if end_id is not None and (
        ids.count(end_id) != len(positions)
        or any(p + 1 == len(ids) or ids[p + 1] != end_id for p in positions)
    ):
        raise ValueError(
            "N4 rendered image tokens must each be followed by the processor "
            "image_end_token. A template that rewrites the image placeholder, or a "
            "reserved <nemo:*> tag split across text parts, causes this."
        )
    break_id = marker_ids.get(MM_BREAK_MARKER)
    if break_id is not None and break_id in ids:
        raise ValueError(
            "N4 rendered text contains an image_break_token before expansion."
        )
    tokens = torch.tensor(ids, dtype=torch.long)
    starts = [start for start, _ in offsets]
    mask = torch.zeros_like(tokens)
    assistants = [
        i for i, message in enumerate(messages) if message["role"] == "assistant"
    ]
    if not assistants:
        raise NoTrainableTokensError(
            "Processor chat-template conversation has no assistant turn."
        )
    if assistant_turn_loss is not None and len(assistant_turn_loss) != len(assistants):
        raise ValueError(
            "Explicit assistant loss count does not match assistant turns."
        )

    def boundary(prefix: str) -> int:
        if not formatted.startswith(prefix):
            raise ValueError(
                "Processor chat template rewrites history or its generation prefix."
            )
        character_boundary = len(prefix)
        token_boundary = bisect_left(starts, character_boundary)
        if (
            token_boundary > 0 and offsets[token_boundary - 1][1] != character_boundary
        ) or (
            token_boundary < len(offsets)
            and offsets[token_boundary][0] != character_boundary
        ):
            raise ValueError(
                "Processor chat-template loss boundary merges with adjacent tokens."
            )
        return token_boundary

    for assistant_index, message_index in enumerate(assistants):
        if assistant_turn_loss is not None and not assistant_turn_loss[assistant_index]:
            continue
        if train_only_on_last_assistant_turn and message_index != assistants[-1]:
            continue
        if message_index == 0:
            raise ValueError(
                "Processor chat-template loss requires context before an assistant turn."
            )
        context = render(messages[:message_index], generation=False)
        prompt = render(messages[:message_index], generation=True)
        if not prompt.startswith(context):
            raise ValueError("Processor generation prompt must extend its context.")
        if prompt == context:
            raise ValueError(
                "N4 processor chat template must add a nonempty generation prefix. "
                "The checkpoint chat template must add an assistant generation prefix."
            )
        completed = render(messages[: message_index + 1], generation=False)
        if not completed.startswith(prompt):
            raise ValueError(
                "Assistant output does not match the configured generation prefix."
            )
        # N4 stops generation at im_end. Its following newline separates turns
        # and is context, matching the established N4 loss convention.
        if completed.endswith("<|im_end|>\n"):
            completed = completed[:-1]
        if not completed.endswith("<|im_end|>"):
            raise ValueError("N4 assistant targets must end with <|im_end|>.")
        lower, upper = boundary(prompt), boundary(completed)
        if upper < lower:
            raise ValueError("Processor assistant loss span is reversed.")
        mask[lower:upper] = 1
    if patch_system is not None:
        # The system-turn rewrite must stay out of the loss.
        system_end = formatted.index("<|im_end|>") + len("<|im_end|>")
        if bool(mask[: boundary(formatted[:system_end])].any()):
            raise ValueError("patch_conversation put the system turn in the loss.")
    return tokens, mask, positions


def validate_n4_processor_template(
    processor: Any, *, enable_thinking: bool | None
) -> None:
    """Reject incompatible assets before Energon can skip every source row."""
    tokenizer = processor.tokenizer
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("N4 processor masking requires a fast tokenizer with offsets.")
    for text, expected in (("<|im_start|>", 10), ("<|im_end|>", 11)):
        if tokenizer.encode(text, add_special_tokens=False) != [expected]:
            raise ValueError(
                f"N4 tokenizer must encode {text!r} as [{expected}]. "
                "Select tokenizer assets compatible with the N4 chat template."
            )
    # The image spelling varies across checkpoints. Training inserts this ID
    # directly; requiring a particular literal would reject compatible assets.
    if _processor_image_token_id(processor) != 18:
        raise ValueError("N4 processor image token must agree with tokenizer ID 18.")
    # This is a startup compatibility check, not a substitute for the actual
    # history renders used to locate every training sample's loss boundaries.
    _processor_template_tokens_and_mask(
        [
            {"role": "user", "content": "N4 template check"},
            {"role": "assistant", "content": "OK"},
        ],
        processor,
        train_only_on_last_assistant_turn=False,
        assistant_turn_loss=None,
        enable_thinking=enable_thinking,
    )

    history = [{"role": "user", "content": "N4 template check"}]

    def probe(
        thinking: bool, effort: str, tools: list[dict[str, Any]] | None = None
    ) -> tuple[str, str]:
        kwargs = {
            "tokenize": False,
            "truncate_history_thinking": False,
            "enable_thinking": thinking,
            "reasoning_effort": effort,
            "tools": tools or [],
        }
        context = processor.apply_chat_template(
            history, add_generation_prompt=False, **kwargs
        )
        prompt = processor.apply_chat_template(
            history, add_generation_prompt=True, **kwargs
        )
        if not isinstance(context, str) or not isinstance(prompt, str):
            raise ValueError("N4 processor template must render one conversation.")
        if not prompt.startswith(context):
            raise ValueError("N4 generation prompt must extend its context.")
        prefix = prompt[len(context) :]
        expected = "<think>" if thinking else "<think></think>"
        if not prefix.endswith(expected):
            raise ValueError(
                "N4 processor template must honor enable_thinking: "
                f"enable_thinking={thinking} requires a generation prefix "
                f"ending in {expected!r}. Migrate the checkpoint's HF assets."
            )
        _processor_template_tokens_and_mask(
            [*history, {"role": "assistant", "content": "OK"}],
            processor,
            train_only_on_last_assistant_turn=False,
            assistant_turn_loss=None,
            enable_thinking=thinking,
            reasoning_effort=effort,
            tools=tools,
        )
        return context, prefix

    contexts: dict[tuple[bool, str], str] = {}
    for effort in ("medium", "high", "max"):
        thinking_context, thinking_prefix = probe(True, effort)
        plain_context, plain_prefix = probe(False, effort)
        if thinking_prefix == plain_prefix:
            raise ValueError(
                "N4 thinking and no-thinking generation prefixes must differ."
            )
        contexts[True, effort] = thinking_context
        contexts[False, effort] = plain_context
    if len({contexts[True, effort] for effort in ("medium", "high", "max")}) != 3:
        raise ValueError(
            "N4 processor template must honor reasoning_effort=medium/high/max "
            "with distinct thinking contexts. Migrate the checkpoint's HF assets."
        )

    tool_name = "n4_startup_lookup"
    tools = [
        {
            "type": "function",
            "function": {
                "name": tool_name,
                "description": "Look up the startup check value.",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    for thinking in (True, False):
        context, _ = probe(thinking, "high", tools)
        if context == contexts[thinking, "high"] or tool_name not in context:
            raise ValueError(
                "N4 processor template must render supplied tool definitions "
                "in both thinking modes. Migrate the checkpoint's HF assets."
            )


def _reject_message_boundary_tokens(value: object) -> None:
    """Reject literal delimiters that would be mistaken for loss boundaries."""
    if isinstance(value, str):
        if "<|im_start|>" in value or "<|im_end|>" in value:
            raise ValueError("Native OpenAI data contains a reserved message boundary.")
    elif isinstance(value, dict):
        for key, item in value.items():
            _reject_message_boundary_tokens(key)
            _reject_message_boundary_tokens(item)
    elif isinstance(value, list):
        for item in value:
            _reject_message_boundary_tokens(item)


def tokenize_nemotron_conversation(
    messages: list[dict[str, Any]],
    *,
    processor: Any,
    prompt_format: str,
    skip_chat_template: bool,
    train_only_on_last_assistant_turn: bool,
    tool_response_as_turn_boundary: bool,
    assistant_turn_loss: list[bool] | None,
    complete_conversation: list[dict[str, Any]] | None = None,
    tools: list[dict[str, Any]] | None = None,
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
    image_token_id: int | None = None,
    raw_tokenizer: ByteBoundaries | None = None,
    patch_system: Callable[[str], str] | None = None,
) -> list[dict[str, Any]]:
    """Tokenize once and return the exact reference target as a binary mask."""
    tokenizer = processor.tokenizer
    if image_token_id is None:
        image_token_id = _processor_image_token_id(processor)
    rendered_messages = _renderable_messages(messages)
    if not skip_chat_template and prompt_format == "processor_chat_template":
        rendered_messages, enable_thinking = prepare_n4_conversation_thinking(
            rendered_messages,
            reasoning_effort=reasoning_effort,
            enable_thinking=enable_thinking,
        )
        _reject_message_boundary_tokens(rendered_messages)
        _reject_message_boundary_tokens(tools)
    if tools is not None and (
        skip_chat_template or prompt_format != "processor_chat_template"
    ):
        raise ValueError("Native tools require the processor chat template.")
    if patch_system is not None and (
        skip_chat_template or prompt_format != "processor_chat_template"
    ):
        raise ValueError("patch_system requires the processor chat template.")
    if assistant_turn_loss is not None and tool_response_as_turn_boundary:
        raise ValueError(
            "Explicit assistant loss is incompatible with tool-response boundaries."
        )
    if tool_response_as_turn_boundary and not train_only_on_last_assistant_turn:
        raise ValueError(
            "Tool-response boundaries require train_only_on_last_assistant_turn."
        )
    if tool_response_as_turn_boundary and skip_chat_template:
        raise ValueError(
            "Tool-response boundaries are unsupported with skip_chat_template."
        )
    if train_only_on_last_assistant_turn and prompt_format not in {
        "nemotron6-moe",
        "processor_chat_template",
    }:
        raise ValueError(
            "train_only_on_last_assistant_turn is supported only for "
            "nemotron6-moe and processor_chat_template."
        )
    if assistant_turn_loss is not None:
        if prompt_format not in {"nemotron6-moe", "processor_chat_template"}:
            raise ValueError(
                "Explicit assistant loss is supported only for nemotron6-moe "
                "and processor_chat_template."
            )
        if train_only_on_last_assistant_turn:
            raise ValueError(
                "Explicit assistant loss is incompatible with last-assistant-only loss."
            )
        if skip_chat_template:
            raise ValueError(
                "Explicit assistant loss is incompatible with skip_chat_template."
            )
        if any(type(value) is not bool for value in assistant_turn_loss):
            raise ValueError("Explicit assistant loss values must be booleans.")
        if not any(assistant_turn_loss):
            raise ValueError("Explicit assistant loss requires one selected turn.")

    if skip_chat_template:
        # This path bypasses the chat template and never splices markers. The
        # leaves that use it are text-only, so a marker here means a media
        # placeholder reached a path that cannot expand it.
        if any(
            MM_MARKER in str(message.get("content", ""))
            for message in rendered_messages
        ):
            raise ValueError(
                "Nemotron skip_chat_template does not support media "
                "placeholders; found the multimodal marker in the conversation."
            )
        placeholder_positions = []
        tokenize_raw = (
            raw_tokenizer if raw_tokenizer is not None else _raw_tokens_and_mask
        )
        tokens, token_loss_mask = tokenize_raw(rendered_messages, tokenizer)
    else:
        template = (
            _NEMOTRON_H_5P5_TEMPLATE
            if prompt_format == "nemotron-h-5p5-reasoning"
            else None
        )
        if prompt_format == "processor_chat_template":
            if tool_response_as_turn_boundary:
                raise ValueError(
                    "Processor chat-template formatting does not support "
                    "tool-response turn boundaries."
                )
            tokens, token_loss_mask, placeholder_positions = (
                _processor_template_tokens_and_mask(
                    rendered_messages,
                    processor,
                    train_only_on_last_assistant_turn=(
                        train_only_on_last_assistant_turn
                    ),
                    assistant_turn_loss=assistant_turn_loss,
                    image_token_id=image_token_id,
                    tools=tools,
                    enable_thinking=enable_thinking,
                    reasoning_effort=reasoning_effort,
                    patch_system=patch_system,
                )
            )
        elif prompt_format == "nemotron6-moe":
            _validate_nemotron6_tokenizer(tokenizer)
        elif prompt_format != "nemotron-h-5p5-reasoning":
            raise ValueError(f"Unsupported Nemotron prompt format {prompt_format!r}.")
        if prompt_format != "processor_chat_template":
            rendered_text = tokenizer.apply_chat_template(
                rendered_messages,
                tokenize=False,
                add_generation_prompt=False,
                chat_template=template,
                truncate_history_thinking=False,
            )
            if isinstance(rendered_text, list):
                if len(rendered_text) != 1:
                    raise ValueError(
                        "Nemotron chat template returned several conversations."
                    )
                rendered_text = rendered_text[0]
            tokens, placeholder_positions = _encode_with_marker_splices(
                rendered_text,
                tokenizer,
                image_token_id=image_token_id,
            )

        if prompt_format == "nemotron-h-5p5-reasoning":
            target = tokens.clone()
            boundaries = torch.where(tokens == 11)[0]
            if len(boundaries) < 2:
                raise ValueError(
                    "Nemotron-H conversation has incomplete turn boundaries."
                )
            target[: boundaries[1]] = IGNORE_INDEX
            for index in range(1, len(boundaries)):
                if index % 2 == 0:
                    target[boundaries[index] : boundaries[index + 1]] = IGNORE_INDEX
                else:
                    target[boundaries[index] : boundaries[index] + 3] = IGNORE_INDEX
            system_positions = torch.where(tokens == 10)[0]
            if len(system_positions) > 1:
                special_positions = torch.sort(
                    torch.cat(
                        [
                            torch.where(tokens == 10)[0],
                            torch.where(tokens == 11)[0],
                            torch.where(tokens == 12)[0],
                        ]
                    )
                ).values
                for system_position in system_positions[1:]:
                    next_special = special_positions[
                        special_positions > system_position
                    ]
                    if len(next_special):
                        target[system_position : next_special[0]] = IGNORE_INDEX
            token_loss_mask = (target != IGNORE_INDEX).to(dtype=torch.long)
        elif prompt_format == "nemotron6-moe":
            token_loss_mask = torch.zeros_like(tokens)
            assistant_indices = _nemotron6_assistant_indices(
                tokens,
                train_only_on_last_assistant_turn=train_only_on_last_assistant_turn,
                has_nonempty_thinking_trace=_has_nonempty_thinking_trace(
                    rendered_messages
                ),
                tool_response_as_turn_boundary=tool_response_as_turn_boundary,
                native_tool_boundaries=_native_tool_boundary_mask(rendered_messages),
            )
            if assistant_turn_loss is not None:
                if len(assistant_indices) != len(assistant_turn_loss):
                    raise ValueError(
                        "Explicit assistant loss count does not match rendered "
                        "assistant boundaries."
                    )
                assistant_indices = assistant_indices[
                    torch.tensor(assistant_turn_loss, dtype=torch.bool)
                ]
            end_indices = torch.where(tokens == _MESSAGE_END_TOKEN_ID)[0]
            for assistant_index in assistant_indices:
                lower = int(assistant_index)
                if (
                    lower + 1 >= len(tokens)
                    or tokens[lower + 1] != _LINE_BREAK_TOKEN_ID
                ):
                    raise ValueError("Invalid Nemotron 6 assistant start boundary.")
                following_ends = end_indices[end_indices > lower]
                if len(following_ends) == 0:
                    raise ValueError("Missing Nemotron 6 assistant end boundary.")
                upper = int(following_ends[0])
                if (
                    upper + 1 >= len(tokens)
                    or tokens[upper + 1] != _LINE_BREAK_TOKEN_ID
                ):
                    raise ValueError("Invalid Nemotron 6 assistant end boundary.")
                token_loss_mask[lower + 2 : upper + 1] = 1

    # Source text must not forge the checkpoint's positive media token ID.
    # In newer HF processors that token is <img>, rather than legacy <image>.
    # Reject at sample encoding, where Energon can skip the row, before packing
    # makes the unmatched placeholder a fatal encoder-sharding inconsistency.
    image_positions = torch.where(tokens == image_token_id)[0]
    if image_positions.tolist() != placeholder_positions:
        raise ValueError(
            f"Source text has {len(image_positions)} reserved image tokens "
            f"({tokenizer.convert_ids_to_tokens(image_token_id)!r}) for "
            f"{len(placeholder_positions)} attached-media placeholders."
        )

    if len(tokens) == 0 or not bool(token_loss_mask.any()):
        target = tokens.clone()
        target[token_loss_mask == 0] = IGNORE_INDEX
        detokenized = tokenizer.decode(
            tokens.tolist(), clean_up_tokenization_spaces=False
        )
        conversation = "".join(
            f"{message.get('role')}: {message.get('content')}\n"
            for message in complete_conversation or rendered_messages
        )
        raise NoTrainableTokensError(
            f"target is empty: {target}, DETOKENIZED:\n\n{detokenized}"
            f"\n\nCONVERSATION:\n\n{conversation}"
        )
    return [
        {
            "role": "assistant",
            "content": "",
            "token_ids": tokens,
            "token_loss_mask": token_loss_mask,
            "visual_placeholder_positions": placeholder_positions,
        }
    ]


__all__ = [
    "IGNORE_INDEX",
    "MM_MARKER",
    "RESERVED_MEDIA_TAGS",
    "NoTrainableTokensError",
    "tokenize_nemotron_conversation",
    "LEGACY_RESERVED_MEDIA_TAGS",
    "reserved_media_tags",
    "validate_text_content",
    "validate_source_media_tags",
]
