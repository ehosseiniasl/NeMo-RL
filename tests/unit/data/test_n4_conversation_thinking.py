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

"""Conversation-mode selection needs no external tokenizer assets."""

from copy import deepcopy

import pytest

from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_tokenization import (
    prepare_n4_conversation_thinking,
)


@pytest.mark.parametrize(
    "assistant,thinking,expected",
    [
        ({"content": "Answer"}, False, {"content": "Answer"}),
        (
            {"content": "Answer", "reasoning_content": "R"},
            True,
            {"content": "Answer", "reasoning_content": "R"},
        ),
        (
            {"content": "<think>R</think>Answer"},
            True,
            {"content": "<think>R</think>Answer"},
        ),
        (
            {"content": "<think> \r\n </think> Answer\r\n"},
            False,
            {"content": "<think></think> Answer\r\n"},
        ),
        (
            {"content": "Answer", "reasoning_content": "\n\t "},
            False,
            {"content": "Answer", "reasoning_content": ""},
        ),
        (
            {"content": "<think>STALE</think>Answer", "reasoning_content": ""},
            False,
            {"content": "<think>STALE</think>Answer", "reasoning_content": ""},
        ),
        (
            {"content": "The tags are <think> and </think>."},
            False,
            {"content": "The tags are <think> and </think>."},
        ),
        (
            {
                "content": [
                    {"type": "text", "text": "<think>R"},
                    {"type": "text", "text": "</think>Answer"},
                ]
            },
            True,
            {"content": "<think>R</think>Answer"},
        ),
    ],
)
def test_reasoning_selection_matches_forge_precedence(assistant, thinking, expected):
    messages = [
        {"role": "user", "content": "<think>Not assistant reasoning</think>"},
        {"role": "assistant", **assistant},
    ]
    original = deepcopy(messages)
    normalized, selected = prepare_n4_conversation_thinking(messages)
    assert selected is thinking
    assert normalized[1] == {"role": "assistant", **expected}
    assert messages == original


@pytest.mark.parametrize("reasoning_index", [0, 1])
def test_any_reasoning_keeps_whole_conversation_in_thinking_mode(reasoning_index):
    assistants = [
        {"role": "assistant", "content": "<think> \n</think>A"},
        {"role": "assistant", "content": "B"},
    ]
    assistants[reasoning_index]["reasoning_content"] = "Preserve this reasoning."
    messages = [{"role": "user", "content": "Question"}, *assistants]
    original = deepcopy(messages)
    normalized, thinking = prepare_n4_conversation_thinking(messages)
    assert thinking is True
    assert normalized == original
    assert messages == original


@pytest.mark.parametrize("effort", ["medium", "high", "max"])
@pytest.mark.parametrize(
    "assistant",
    [
        {"content": "Answer"},
        {"content": "Answer", "reasoning_content": ""},
        {"content": "Answer", "reasoning_content": "\n\t "},
        {"content": "<think> \r\n </think>Answer"},
    ],
)
def test_explicit_source_effort_preserves_empty_reasoning_as_thinking(
    effort, assistant
):
    messages = [
        {"role": "user", "content": "Question"},
        {"role": "assistant", **assistant},
    ]
    original = deepcopy(messages)
    normalized, thinking = prepare_n4_conversation_thinking(
        messages, reasoning_effort=effort
    )
    assert thinking is True
    assert normalized == original
    assert messages == original


@pytest.mark.parametrize("content", ["<think>", "<think>unfinished"])
@pytest.mark.parametrize("effort", [None, "high"])
def test_unterminated_leading_reasoning_is_not_silently_classified_as_no_thinking(
    content, effort
):
    with pytest.raises(ValueError, match="unterminated"):
        prepare_n4_conversation_thinking(
            [{"role": "assistant", "content": content}], reasoning_effort=effort
        )
