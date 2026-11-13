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

"""Conditioning belongs to rows, with optional per-source defaults."""

from copy import deepcopy

import pytest
from pydantic import ValidationError

from nemo_rl.data.energon.config import EnergonTaskEncoderOptions
from nemo_rl.data.energon.multimodal.cookers.generic import cook_conversation
from nemo_rl.data.energon.multimodal.cookers.nemotron4 import (
    cook_general_conversations_jsonl,
    cook_general_conversations_webdataset,
    cook_nemotron_conversation,
)
from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_tokenization import (
    n4_sample_thinking_options,
    prepare_n4_conversation_thinking,
)

pytestmark = pytest.mark.mcore


def crude(payload, source=None):
    return {
        "__key__": "one-source",
        "__restore_key__": ("test",),
        "__sources__": (),
        "__subflavors__": source or {},
        "json": payload,
    }


@pytest.mark.parametrize(
    "key,value",
    [
        ("enable_thinking", True),
        ("enable_thinking", False),
        ("reasoning_effort", "high"),
        ("auto_thinking", True),
        ("auto_thinking", False),
    ],
)
def test_run_wide_selection_is_not_a_valid_encoder_option(key, value):
    with pytest.raises(ValidationError, match="Extra inputs"):
        EnergonTaskEncoderOptions(
            prompt_format="processor_chat_template", **{key: value}
        )


@pytest.mark.parametrize(
    "row,source,expected",
    [
        ({"reasoning_effort": "medium"}, {"reasoning_effort": "max"}, (None, "medium")),
        ({"enable_thinking": False}, {"reasoning_effort": "max"}, (False, None)),
        ({"reasoning_effort": "medium"}, {"enable_thinking": False}, (None, "medium")),
        ({"enable_thinking": True}, {"reasoning_effort": "max"}, (True, "max")),
        ({}, {"reasoning_effort": "max"}, (None, "max")),
        ({}, {"enable_thinking": False}, (False, None)),
        ({}, {}, (None, None)),
    ],
)
def test_row_labels_override_source_defaults_without_mutation(row, source, expected):
    payload = {
        "messages": [
            {"role": "user", "content": "Q"},
            {"role": "assistant", "content": "A"},
        ],
        **row,
    }
    before = deepcopy((payload, source))
    sample = cook_conversation(crude(payload, source))
    assert n4_sample_thinking_options(sample) == expected
    assert (payload, source) == before


@pytest.mark.parametrize(
    "labels",
    [
        {"enable_thinking": "false"},
        {"enable_thinking": 0},
        {"enable_thinking": []},
        {"reasoning_effort": "low"},
        {"reasoning_effort": False},
        {"reasoning_effort": []},
        {"enable_thinking": False, "reasoning_effort": "max"},
    ],
)
@pytest.mark.parametrize("at_source", [False, True])
def test_invalid_or_conflicting_labels_are_rejected(labels, at_source):
    payload = {
        "messages": [
            {"role": "user", "content": "Q"},
            {"role": "assistant", "content": "A"},
        ]
    }
    if not at_source:
        payload.update(labels)
    sample = cook_conversation(crude(payload, labels if at_source else None))
    with pytest.raises(ValueError):
        n4_sample_thinking_options(sample)


@pytest.mark.parametrize(
    "assistant",
    [
        {"role": "assistant", "content": "A", "reasoning_content": "R"},
        {"role": "assistant", "content": "<think>R</think>A"},
    ],
)
def test_explicit_no_thinking_never_discards_reasoning(assistant):
    with pytest.raises(ValueError, match="no-thinking conflicts"):
        prepare_n4_conversation_thinking(
            [{"role": "user", "content": "Q"}, assistant], enable_thinking=False
        )


@pytest.mark.parametrize(
    "labels",
    [
        {"reasoning_effort": "medium"},
        {"reasoning_effort": "high"},
        {"reasoning_effort": "max"},
        {"enable_thinking": False},
        {},
    ],
)
@pytest.mark.parametrize(
    "cooker,schema",
    [
        (
            cook_conversation,
            {
                "messages": [
                    {"role": "user", "content": "Q"},
                    {"role": "assistant", "content": "A"},
                ]
            },
        ),
        (
            cook_nemotron_conversation,
            {
                "conversation": [
                    {"sender": "user", "fragments": ["Q"]},
                    {"sender": "assistant", "fragments": ["A"]},
                ]
            },
        ),
        (
            cook_general_conversations_jsonl,
            {
                "conversations": [
                    {"from": "human", "value": "Q"},
                    {"from": "gpt", "value": "A"},
                ]
            },
        ),
        (
            cook_general_conversations_webdataset,
            {
                "conversations": [
                    {"from": "human", "value": "Q"},
                    {"from": "gpt", "value": "A"},
                ]
            },
        ),
    ],
)
def test_supported_cookers_preserve_row_conditioning(cooker, schema, labels):
    payload = {**deepcopy(schema), **labels}
    original = deepcopy(payload)
    sample = cooker(crude(payload))
    assert sample.enable_thinking is labels.get("enable_thinking")
    assert sample.reasoning_effort == labels.get("reasoning_effort")
    assert payload == original


def test_unrelated_generation_and_classifier_metadata_do_not_label_student():
    sample = cook_conversation(
        crude(
            {
                "messages": [{"role": "assistant", "content": "A"}],
                "generation": {"reasoning_effort": "low"},
                "metadata": {"reasoning_effort": "max"},
            }
        )
    )
    assert n4_sample_thinking_options(sample) == (None, None)
