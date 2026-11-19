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

from functools import partial, update_wrapper
from typing import Any

import pytest

pytest.importorskip("megatron.energon")

pytestmark = pytest.mark.mcore

from megatron.energon import Cooker

from nemo_rl.data.energon.multimodal.cookers.nemotron4 import (
    EXPLICIT_ASSISTANT_LOSS_COOK,
    EXPLICIT_ASSISTANT_LOSS_FIELD,
    EXPLICIT_ASSISTANT_LOSS_MODE,
    cook_general_conversations_jsonl,
    cook_general_conversations_jsonl_explicit_loss_v1,
)

_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file.",
            "parameters": {
                "type": "object",
                "properties": {"filePath": {"type": "string"}},
                "required": ["filePath"],
            },
        },
    }
]


def _row(*, tools: Any = None, explicit: bool = True) -> dict[str, Any]:
    conversations: list[dict[str, Any]] = [
        {"from": "system", "value": "You are a coding agent."},
        {"from": "user", "value": "Fix the bug."},
        {"from": "assistant", "value": "Done."},
    ]
    subflavors: dict[str, Any] = {}
    if explicit:
        conversations[-1]["loss"] = True
        subflavors = {
            "cook": EXPLICIT_ASSISTANT_LOSS_COOK,
            "loss_mask_mode": EXPLICIT_ASSISTANT_LOSS_MODE,
            "assistant_loss_mask_field": EXPLICIT_ASSISTANT_LOSS_FIELD,
        }
    payload: dict[str, Any] = {"conversations": conversations}
    if tools is not None:
        payload["tools"] = tools
    return {
        "__key__": "row",
        "__restore_key__": ("row",),
        "__subflavors__": subflavors,
        "__sources__": (),
        "json": payload,
    }


def test_explicit_loss_cooker_keeps_the_row_tools() -> None:
    cooked = cook_general_conversations_jsonl_explicit_loss_v1(_row(tools=_TOOLS))

    assert cooked.tools == _TOOLS


def test_explicit_loss_cooker_without_tools_is_unchanged() -> None:
    cooked = cook_general_conversations_jsonl_explicit_loss_v1(_row())

    assert cooked.tools is None


def test_plain_jsonl_cooker_still_ignores_tools() -> None:
    cooked = cook_general_conversations_jsonl(_row(tools=_TOOLS, explicit=False))

    assert cooked.tools is None


def test_explicit_loss_cooker_treats_empty_tools_as_none() -> None:
    cooked = cook_general_conversations_jsonl_explicit_loss_v1(_row(tools=[]))

    assert cooked.tools is None


@pytest.mark.parametrize(
    "tools",
    [{"type": "function"}, "read", [_TOOLS[0], "read"]],
    ids=["object", "string", "non_object_entry"],
)
def test_explicit_loss_cooker_rejects_malformed_tools(tools: Any) -> None:
    with pytest.raises(ValueError, match="tools must be a list of objects"):
        cook_general_conversations_jsonl_explicit_loss_v1(_row(tools=tools))


def test_explicit_loss_cooker_is_detected_as_configured() -> None:
    from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_multimodal import (
        _uses_explicit_loss_cooker,
    )

    fn = cook_general_conversations_jsonl_explicit_loss_v1
    with_options = update_wrapper(partial(fn), fn)
    assert _uses_explicit_loss_cooker([Cooker(fn)])
    assert _uses_explicit_loss_cooker([Cooker(with_options)])
    assert _uses_explicit_loss_cooker([fn])
    assert not _uses_explicit_loss_cooker([Cooker(cook_general_conversations_jsonl)])
    assert not _uses_explicit_loss_cooker([])


@pytest.mark.parametrize("prompt_format", ["nemotron6-moe", "nemotron-h-5p5-reasoning"])
def test_explicit_loss_cooker_needs_processor_chat_template(prompt_format: str) -> None:
    from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_multimodal import (
        Nemotron4MultiModalTaskEncoder,
    )

    with pytest.raises(ValueError, match="only prompt_format=processor_chat_template"):
        Nemotron4MultiModalTaskEncoder(
            adapter=None,
            cooker_functions=[
                Cooker(cook_general_conversations_jsonl_explicit_loss_v1)
            ],
            include_source_ids=False,
            prompt_format=prompt_format,
        )
