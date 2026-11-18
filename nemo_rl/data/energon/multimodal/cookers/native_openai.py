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

"""Cook native OpenAI messages without discarding reasoning or tool metadata."""

import json
from copy import deepcopy

from megatron.energon import CrudeSample, basic_sample_keys, stateless

from nemo_rl.data.energon.multimodal.cookers.generic import _get_crude_payload
from nemo_rl.data.energon.multimodal.model_families import supports_model_families
from nemo_rl.data.energon.multimodal.types import CanonicalSFTSample


@supports_model_families("nemotron")
@stateless
def cook_native_openai_messages_jsonl(
    sample: CrudeSample, *, validate_tool_ids: bool = False
) -> CanonicalSFTSample:
    """Preserve text/reasoning/tools and map train_turns_mask to turn loss.

    A row's optional train_turns_mask has one flag per message. When present,
    each assistant message gets train_on_message from its flag, so only the
    selected turns are trained; rows without a mask train every assistant turn.
    Each flag must be 0, 1, true or false. A masked row is an error in a source
    with train_only_on_last_assistant_turn, because that mode ignores the mask.
    Only the nemotron4_multimodal task encoder applies the mask; the legacy
    nemotron encoders and generic_sft reject masked rows.

    The native N4 text template renders tool trajectories in stored order. Its
    cooker defaults to order-based handling for sources without reliable IDs.
    Set validate_tool_ids=True to retain strict linking. Other cookers, prompt
    formats, and attached-media paths always retain strict ID validation.
    """
    if type(validate_tool_ids) is not bool:
        raise ValueError("validate_tool_ids must be a boolean.")
    payload = _get_crude_payload(sample)
    messages = deepcopy(payload.get("messages"))
    if not isinstance(messages, list) or not messages:
        raise ValueError("Native OpenAI samples require a non-empty messages list.")
    tools = deepcopy(payload.get("tools"))
    if tools is not None and not isinstance(tools, list):
        raise ValueError("Native OpenAI tools must be a list when present.")
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("Native OpenAI messages must be objects.")
        content = message.get("content")
        if content is None:
            content = ""
        if isinstance(content, list):
            if any(
                not isinstance(part, dict)
                or part.get("type") not in {"text", "input_text"}
                or not isinstance(part.get("text", ""), str)
                for part in content
            ):
                raise ValueError(
                    "Native OpenAI text training requires text-only parts."
                )
            content = "".join(part.get("text", "") for part in content)
        if not isinstance(content, str):
            raise ValueError("Native OpenAI text training requires string content.")
        reasoning = message.get("reasoning_content")
        if reasoning is not None and not isinstance(reasoning, str):
            raise ValueError("Native OpenAI reasoning_content must be text.")
        message["content"] = content
        calls = message.get("tool_calls")
        if calls is None:
            calls = []
        if not isinstance(calls, list):
            raise ValueError("Native OpenAI tool_calls must be a list.")
        for call in calls:
            if not isinstance(call, dict):
                raise ValueError("Native OpenAI tool calls must be objects.")
            function = call.get("function", call)
            if not isinstance(function, dict):
                raise ValueError("Native OpenAI tool calls require a function object.")
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
                function["arguments"] = arguments
            if arguments is not None and not isinstance(arguments, dict):
                raise ValueError("Native OpenAI function arguments must be an object.")
    mask = payload.get("train_turns_mask")
    if mask is not None:
        if not isinstance(mask, list) or len(mask) != len(messages):
            raise ValueError("train_turns_mask must have one flag per message.")
        # bool("0") is True, so accept only real 0/1 flags.
        if any(type(flag) not in (bool, int) or flag not in (0, 1) for flag in mask):
            raise ValueError("train_turns_mask flags must be 0, 1, true or false.")
        subflavors = sample.get("__subflavors__") or {}
        if subflavors.get("train_only_on_last_assistant_turn", False):
            # The encoder then trains only the last assistant turn and does not
            # read train_on_message, so the row mask would be lost silently.
            raise ValueError(
                "train_turns_mask conflicts with train_only_on_last_assistant_turn; "
                "set train_only_on_last_assistant_turn: false for this source."
            )
        for message, flag in zip(messages, mask):
            if message["role"] == "assistant":
                message["train_on_message"] = bool(flag)
        if not any(message.get("train_on_message") for message in messages):
            raise ValueError("train_turns_mask selects no assistant turn.")
    return CanonicalSFTSample(
        **basic_sample_keys(sample),
        messages=messages,
        media=[],
        tools=tools or None,
        validate_tool_ids=validate_tool_ids,
        enable_thinking=payload.get("enable_thinking"),
        reasoning_effort=payload.get("reasoning_effort"),
    )
