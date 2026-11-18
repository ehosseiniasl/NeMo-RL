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

"""Offline N4 masking checks; N4_TOKENIZER_PATH selects full production assets."""

import os
from copy import deepcopy
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from transformers import (
    AutoTokenizer,
    PixtralImageProcessor,
    PreTrainedTokenizerBase,
    ProcessorMixin,
)

pytestmark = pytest.mark.mcore

pytest.importorskip("megatron.energon")

from nemo_rl.data.energon import sft_dataloader
from nemo_rl.data.energon.config import EnergonLoaderConfig
from nemo_rl.data.energon.multimodal.cookers.generic import cook_conversation
from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_multimodal import (
    _render_omni_messages,
)
from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_tokenization import (
    MM_MARKER,
    _encode_with_marker_splices,
    validate_n4_processor_template,
)
from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_visual import (
    COMPACT_IMAGE_PLACEHOLDER,
    _tokenize_nemotron_sample,
)
from tools.audit_n4_chat_template import example_cases, inspect_log

# N4 processors reserve ID 18; checkpoint vocabularies use different spellings.
IMAGE_TOKEN_ID = 18


class TemplateProcessor(ProcessorMixin):
    """Use HF's actual processor renderer with local tokenizer assets."""

    attributes = ["tokenizer"]
    tokenizer_class = "PreTrainedTokenizerBase"

    def __init__(self, tokenizer):
        super().__init__(tokenizer=tokenizer, chat_template=tokenizer.chat_template)
        self.tokenizer = tokenizer
        self.image_token_id = IMAGE_TOKEN_ID
        self.image_end_token = tokenizer.convert_ids_to_tokens(19)
        self.image_break_token = tokenizer.convert_ids_to_tokens(20)


@pytest.fixture(scope="module")
def base_tokenizer() -> PreTrainedTokenizerBase:
    path = os.environ.get("N4_TOKENIZER_PATH") or str(
        Path(__file__).parent / "assets" / "n4_forge_v7"
    )
    # Missing assets are an error, including in CI; the suite must not disappear.
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    assert tokenizer.chat_template, (
        "N4_TOKENIZER_PATH must include chat_template.jinja or a tokenizer_config chat_template."
    )
    return tokenizer


@pytest.fixture
def tokenizer(base_tokenizer: PreTrainedTokenizerBase) -> PreTrainedTokenizerBase:
    template = base_tokenizer.chat_template
    apply = base_tokenizer.apply_chat_template
    try:
        yield base_tokenizer
    finally:
        base_tokenizer.chat_template = template
        base_tokenizer.apply_chat_template = apply


@pytest.mark.parametrize("enable_thinking", [True, False])
def test_native_generation_prefix_has_no_inserted_newline(
    tokenizer: PreTrainedTokenizerBase, enable_thinking: bool
) -> None:
    messages = [{"role": "user", "content": "Question"}]
    kwargs = {"tokenize": False, "enable_thinking": enable_thinking}
    context = tokenizer.apply_chat_template(
        messages, add_generation_prompt=False, **kwargs
    )
    prompt = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, **kwargs
    )
    expected = "<|im_start|>assistant\n<think>"
    if not enable_thinking:
        expected += "</think>"
    assert context.endswith("\n")
    assert prompt == context + expected


def encode(
    payload: dict[str, Any],
    tokenizer: PreTrainedTokenizerBase,
    *,
    enable_thinking: bool,
) -> tuple[str, str, int]:
    original = deepcopy(payload)
    sample = cook_conversation(
        {
            "__key__": "native-test",
            "__restore_key__": ("native-test",),
            "__subflavors__": {
                "skip_chat_template": False,
                "train_only_on_last_assistant_turn": False,
            },
            "__sources__": (),
            "json": payload,
        }
    )
    messages, media = _render_omni_messages(
        sample,
        temporal_patch_size=1,
        prompt_format="processor_chat_template",
        thinking_trace_format="ultra",
        relax_thinking_trace_check=True,
    )
    assert not media
    sample.enable_thinking = enable_thinking
    log = _tokenize_nemotron_sample(
        sample,
        messages,
        processor=TemplateProcessor(tokenizer),
        image_token_id=IMAGE_TOKEN_ID,
        prompt_format="processor_chat_template",
    )[0]
    rendered = tokenizer.apply_chat_template(
        sample.messages,
        tools=sample.tools or [],
        tokenize=False,
        add_generation_prompt=False,
        truncate_history_thinking=False,
        enable_thinking=enable_thinking,
    )
    assert log["token_ids"].tolist() == tokenizer.encode(
        rendered, add_special_tokens=False
    )
    assert payload == original
    supervised = tokenizer.decode(
        log["token_ids"][log["token_loss_mask"].bool()].tolist()
    )
    return rendered, supervised, len(log["token_ids"])


@pytest.mark.parametrize("enable_thinking", [True, False])
@pytest.mark.parametrize(
    "field",
    ["reasoning_content", "tool_arguments", "tool_description", "tool_parameter"],
)
def test_native_rejects_reserved_media_markers(
    tokenizer: PreTrainedTokenizerBase, enable_thinking: bool, field: str
) -> None:
    """Metadata rendered by the template must not forge a visual placeholder."""
    assistant = {"role": "assistant", "content": "Done."}
    function = {
        "name": "inspect",
        "description": "Inspect a file.",
        "parameters": {"type": "object", "properties": {}},
    }
    payload = {
        "messages": [{"role": "user", "content": "Inspect the HTML."}, assistant],
        "tools": [{"type": "function", "function": function}],
    }
    if field == "reasoning_content":
        assistant["reasoning_content"] = f"The HTML contains an {MM_MARKER} tag."
    elif field == "tool_arguments":
        assistant["tool_calls"] = [
            {
                "id": "lookup-call",
                "type": "function",
                "function": {"name": "inspect", "arguments": {"text": MM_MARKER}},
            }
        ]
    elif field == "tool_description":
        function["description"] = f"Inspect the {MM_MARKER} tag."
    else:
        function["parameters"]["properties"]["text"] = {
            "type": "string",
            "description": f"The {MM_MARKER} tag.",
        }
    with pytest.raises(ValueError, match="literal"):
        encode(payload, tokenizer, enable_thinking=enable_thinking)


def test_image_marker_splicing_preserves_attached_media(
    tokenizer: PreTrainedTokenizerBase,
) -> None:
    image_id = IMAGE_TOKEN_ID
    ids, positions = _encode_with_marker_splices(
        f"Before {MM_MARKER} between {MM_MARKER} after.",
        tokenizer,
        image_token_id=image_id,
    )
    assert (ids == image_id).nonzero().flatten().tolist() == positions
    assert len(positions) == 2
    image_token = tokenizer.convert_ids_to_tokens(image_id)
    assert tokenizer.decode(ids.tolist()) == (
        f"Before {image_token} between {image_token} after."
    )


@pytest.mark.parametrize("enable_thinking", [True, False])
@pytest.mark.parametrize("with_tool", [True, False])
@pytest.mark.parametrize("with_history", [True, False])
def test_generation_prefix_is_context(
    tokenizer, enable_thinking, with_tool, with_history
):
    tokenizer.apply_chat_template = partial(
        tokenizer.apply_chat_template, enable_thinking=enable_thinking
    )
    messages = [
        {"role": "system", "content": "SYSTEM_CONTEXT"},
        {"role": "user", "content": "USER_CONTEXT"},
    ]
    expected = []
    prefix = "</think>" if enable_thinking else ""
    if with_history:
        messages.extend(
            [
                {"role": "assistant", "content": "EARLIER_ANSWER"},
                {"role": "user", "content": "FOLLOWUP_CONTEXT"},
            ]
        )
        expected.append(prefix + "EARLIER_ANSWER<|im_end|>")
    if with_tool:
        messages.extend(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "lookup-call",
                            "function": {
                                "name": "lookup",
                                "arguments": {"key": "value"},
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "lookup-call",
                    "content": "TOOL_CONTEXT",
                },
            ]
        )
        expected.append(
            prefix
            + "<tool_call>\n<function=lookup>\n<parameter=key>\nvalue\n</parameter>\n</function>\n</tool_call><|im_end|>"
        )
    messages.append({"role": "assistant", "content": "Hola."})
    expected.append(prefix + "Hola.<|im_end|>")
    payload = {"messages": messages, "train_turns_mask": [0] * len(messages)}
    rendered, supervised, _ = encode(
        payload, tokenizer, enable_thinking=enable_thinking
    )
    assert supervised == "".join(expected)
    assert "<think>" not in supervised
    assert "SYSTEM_CONTEXT" in rendered and "SYSTEM_CONTEXT" not in supervised


@pytest.mark.parametrize("with_tool", [True, False])
@pytest.mark.parametrize("with_history", [True, False])
def test_reasoning_and_its_close_tag_remain_targets(tokenizer, with_tool, with_history):
    tokenizer.apply_chat_template = partial(
        tokenizer.apply_chat_template, enable_thinking=True
    )
    messages = [{"role": "user", "content": "question"}]
    expected = []
    if with_history:
        messages.extend(
            [
                {
                    "role": "assistant",
                    "reasoning_content": "PRIOR_REASONING",
                    "content": "PRIOR_ANSWER",
                },
                {"role": "user", "content": "followup"},
            ]
        )
        expected.append("PRIOR_REASONING</think>PRIOR_ANSWER<|im_end|>")
    if with_tool:
        messages.extend(
            [
                {
                    "role": "assistant",
                    "reasoning_content": "TOOL_REASONING",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "lookup-call",
                            "function": {"name": "lookup", "arguments": {}},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "lookup-call", "content": "result"},
            ]
        )
        expected.append(
            "TOOL_REASONING</think><tool_call>\n<function=lookup>\n</function>\n</tool_call><|im_end|>"
        )
    messages.append(
        {
            "role": "assistant",
            "reasoning_content": "FINAL_REASONING",
            "content": "FINAL_ANSWER",
        }
    )
    expected.append("FINAL_REASONING</think>FINAL_ANSWER<|im_end|>")
    payload = {"messages": messages}
    _, supervised, _ = encode(payload, tokenizer, enable_thinking=True)
    assert supervised == "".join(expected)


def test_nonempty_reasoning_conflicts_with_disabled_thinking(tokenizer):
    tokenizer.apply_chat_template = partial(
        tokenizer.apply_chat_template, enable_thinking=False
    )
    payload = {
        "messages": [
            {"role": "user", "content": "question"},
            {
                "role": "assistant",
                "reasoning_content": "reasoning",
                "content": "answer",
            },
        ]
    }
    with pytest.raises(ValueError, match="generation prefix"):
        encode(payload, tokenizer, enable_thinking=False)


@pytest.mark.parametrize("mimo_role", [None, "language", "encoder"])
@pytest.mark.parametrize("split_role", ["train", "validation"])
def test_mixed_row_modes_reach_all_renders_on_one_loader(
    tokenizer, monkeypatch, mimo_role, split_role
):
    config = EnergonLoaderConfig(
        model_family="nemotron",
        task_encoder={
            "name": "nemotron4_multimodal",
            "options": {
                "prompt_format": "processor_chat_template",
                "temporal_patch_size": 1,
            },
        },
        cookers=["generic_conversation"],
    )
    processor = TemplateProcessor(tokenizer)
    processor.patch_size = 16
    processor.spatial_merge_size = 2
    processor.image_break_token = tokenizer.convert_ids_to_tokens(20)
    processor.image_processor = PixtralImageProcessor(
        size={"longest_edge": 1024}, patch_size={"height": 16, "width": 16}
    )
    constructed = []
    make_encoder = sft_dataloader._task_encoder

    class EncoderConstructed(Exception):
        pass

    def capture_encoder(**kwargs):
        constructed.append(make_encoder(**kwargs))
        raise EncoderConstructed

    monkeypatch.setattr(sft_dataloader, "_task_encoder", capture_encoder)
    with pytest.raises(EncoderConstructed):
        sft_dataloader.build_energon_sft_loader(
            data_config={
                "energon": config.model_dump(),
                "add_bos": False,
                "add_eos": False,
                "add_generation_prompt": False,
            },
            source={"path": "/same-source", "split": "train"},
            processor=processor,
            batch_size=1,
            max_sequence_length=4096,
            sequence_length_pad_multiple=8,
            split_role=split_role,
            logical_rank=0,
            logical_world_size=1,
            placement_fingerprint="test",
            only_unmask_final=False,
            mimo_role=mimo_role,
        )
    encoder = constructed[0]
    assert encoder.sequence_length_pad_multiple == 8
    calls = []
    apply = processor.apply_chat_template

    def record(messages, **kwargs):
        calls.append(kwargs)
        return apply(messages, **kwargs)

    monkeypatch.setattr(processor, "apply_chat_template", record)
    # Row labels override the same source's HIGH default, including no-thinking.
    for labels, reasoning, thinking, effort in [
        ({"reasoning_effort": "medium"}, "WHY", True, "medium"),
        ({"reasoning_effort": "max"}, "WHY", True, "max"),
        ({"enable_thinking": False}, "", False, None),
        ({"reasoning_effort": "high"}, "", True, "high"),
        ({}, "WHY", True, "high"),
        ({"enable_thinking": False}, " \n", False, None),
        ({"reasoning_effort": "medium"}, "", True, "medium"),
    ]:
        payload = {
            "messages": [
                {"role": "user", "content": "Q"},
                {"role": "assistant", "reasoning_content": reasoning, "content": "A"},
            ],
            **labels,
        }
        original = deepcopy(payload)
        sample = cook_conversation(
            {
                "__key__": "same-source",
                "__restore_key__": ("test",),
                "__sources__": (),
                "__subflavors__": {"reasoning_effort": "high"},
                "json": payload,
            }
        )
        calls.clear()
        log = encoder.adapter.preencode(sample).message_log[0]
        assert len(calls) == 4
        assert all(c["enable_thinking"] is thinking for c in calls)
        assert all(c.get("reasoning_effort") == effort for c in calls)
        assert all(c["truncate_history_thinking"] is False for c in calls)
        expected = (reasoning + "</think>" if thinking else "") + "A<|im_end|>"
        assert (
            tokenizer.decode(log["token_ids"][log["token_loss_mask"].bool()].tolist())
            == expected
        )
        assert payload == original


@pytest.mark.parametrize("enable_thinking", [True, False])
def test_prefix_follows_template_changes(tokenizer, monkeypatch, enable_thinking):
    # Change both the training turn and inference prefix, without changing Python.
    template = tokenizer.chat_template.replace("<think>", "<think>TEMPLATE_PREFIX ")
    assert template != tokenizer.chat_template
    monkeypatch.setattr(tokenizer, "chat_template", template)
    payload = {
        "messages": [
            {"role": "user", "content": "Translate hello."},
            {"role": "assistant", "content": "Hola."},
        ]
    }
    rendered, supervised, _ = encode(
        payload, tokenizer, enable_thinking=enable_thinking
    )
    assert "TEMPLATE_PREFIX " in rendered
    assert supervised == ("</think>" if enable_thinking else "") + "Hola.<|im_end|>"


@pytest.mark.parametrize("reasoning", ["\nReasoning", "\n\nReasoning", " Reasoning"])
def test_reasoning_leading_whitespace_is_preserved(
    tokenizer: PreTrainedTokenizerBase, reasoning: str
) -> None:
    payload = {
        "messages": [
            {"role": "user", "content": "Question"},
            {"role": "assistant", "reasoning_content": reasoning, "content": "Answer"},
        ]
    }
    rendered, supervised, _ = encode(payload, tokenizer, enable_thinking=True)
    assert f"<think>{reasoning}</think>Answer" in rendered
    assert supervised == f"{reasoning}</think>Answer<|im_end|>"


@pytest.mark.parametrize("reasoning", ["\nReasoning", "\n\nReasoning"])
def test_legacy_template_reasoning_newline_merge_is_rejected(
    tokenizer: PreTrainedTokenizerBase, reasoning: str
) -> None:
    # Keep the boundary guard covered for templates that still insert a newline.
    tokenizer.chat_template = tokenizer.chat_template.replace(
        '"<think>" ~ message.reasoning_content',
        '"<think>\\n" ~ message.reasoning_content',
    ).replace("assistant\\n<think>'", "assistant\\n<think>\\n'")
    payload = {
        "messages": [
            {"role": "user", "content": "Question"},
            {"role": "assistant", "reasoning_content": reasoning, "content": "Answer"},
        ]
    }
    with pytest.raises(ValueError, match="loss boundary merges"):
        encode(payload, tokenizer, enable_thinking=True)


@pytest.mark.parametrize("enable_thinking", [True, False])
def test_text_parts_and_consecutive_assistants_preserve_loss(
    tokenizer, enable_thinking
):
    """Text parts render identically; each adjacent assistant has its own prefix."""
    payload = {
        "tools": [
            {
                "id": "lookup-call",
                "type": "function",
                "function": {
                    "name": "lookup",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": "SYSTEM"}]},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "FIRST"},
                    {"type": "text", "text": "SECOND"},
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": "PLAN"}]},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "lookup-call",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": {}},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "lookup-call", "content": "RESULT"},
            {"role": "assistant", "content": "ANSWER"},
        ],
    }
    rendered, supervised, _ = encode(
        payload, tokenizer, enable_thinking=enable_thinking
    )
    original_render = tokenizer.apply_chat_template(
        payload["messages"],
        tools=payload["tools"],
        tokenize=False,
        enable_thinking=enable_thinking,
        truncate_history_thinking=False,
        add_generation_prompt=False,
    )
    assert rendered == original_render
    prefix = "</think>" if enable_thinking else ""
    assert supervised == (
        prefix
        + "PLAN<|im_end|>"
        + prefix
        + "<tool_call>\n<function=lookup>\n</function>\n</tool_call><|im_end|>"
        + prefix
        + "ANSWER<|im_end|>"
    )


@pytest.mark.parametrize("marker", ["<|im_start|>", "<|im_end|>"])
@pytest.mark.parametrize("field", ["content", "reasoning_content"])
def test_native_source_delimiters_cannot_change_loss_boundaries(
    tokenizer, marker, field
):
    payload = {
        "messages": [
            {"role": "user", "content": "Q"},
            {"role": "assistant", "content": "A", field: "quoted " + marker + " token"},
        ]
    }
    with pytest.raises(ValueError, match="reserved message boundary"):
        encode(payload, tokenizer, enable_thinking=True)


@pytest.mark.parametrize("enable_thinking", [True, False])
def test_processor_path_masks_image_context_and_preserves_expansion_positions(
    tokenizer, enable_thinking
):
    from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_tokenization import (
        tokenize_nemotron_conversation,
    )

    processor = TemplateProcessor(tokenizer)
    messages = [
        {"role": "system", "content": "Describe the image."},
        # The renderer's placeholder: the processor image and end tokens.
        {"role": "user", "content": f"Look: {COMPACT_IMAGE_PLACEHOLDER}"},
        {"role": "assistant", "content": "A cat."},
    ]
    log = tokenize_nemotron_conversation(
        messages,
        processor=processor,
        prompt_format="processor_chat_template",
        skip_chat_template=False,
        train_only_on_last_assistant_turn=False,
        tool_response_as_turn_boundary=False,
        assistant_turn_loss=None,
        enable_thinking=enable_thinking,
    )[0]
    positions = log["visual_placeholder_positions"]
    assert len(positions) == 1
    assert log["token_ids"][positions[0]] == processor.image_token_id
    assert log["token_ids"][positions[0] + 1] == tokenizer.convert_tokens_to_ids(
        processor.image_end_token
    )
    assert log["token_loss_mask"][positions[0]] == 0
    supervised = tokenizer.decode(
        log["token_ids"][log["token_loss_mask"].bool()].tolist()
    )
    assert supervised == ("</think>" if enable_thinking else "") + "A cat.<|im_end|>"


@pytest.mark.parametrize(
    "last_only,turn_loss,expected",
    [
        (False, None, "</think>First<|im_end|></think>Second<|im_end|>"),
        (True, None, "</think>Second<|im_end|>"),
        (False, [True, False], "</think>First<|im_end|>"),
    ],
)
def test_processor_assistant_selection(tokenizer, last_only, turn_loss, expected):
    from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_tokenization import (
        _processor_template_tokens_and_mask,
    )

    tokens, mask, _ = _processor_template_tokens_and_mask(
        [
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "First"},
            {"role": "assistant", "content": "Second"},
        ],
        TemplateProcessor(tokenizer),
        train_only_on_last_assistant_turn=last_only,
        assistant_turn_loss=turn_loss,
        enable_thinking=True,
    )
    assert tokenizer.decode(tokens[mask.bool()].tolist()) == expected


def test_processor_assistant_without_prior_turn_is_rejected(tokenizer):
    with pytest.raises(ValueError, match="requires context"):
        encode(
            {"messages": [{"role": "assistant", "content": "Answer"}]},
            tokenizer,
            enable_thinking=True,
        )


@pytest.mark.parametrize(
    "thinking,case",
    [
        (thinking, case)
        for thinking in [True, False]
        for case in example_cases(thinking)
    ],
    ids=[
        f"{thinking}-{case['name']}"
        for thinking in [True, False]
        for case in example_cases(thinking)
    ],
)
def test_whole_render_and_generation_boundaries(tokenizer, thinking, case):
    sample = cook_conversation(
        {
            "__key__": "whole",
            "__restore_key__": ("whole",),
            "__sources__": (),
            "__subflavors__": {},
            "json": deepcopy(case["payload"]),
        }
    )
    messages, media = _render_omni_messages(
        sample,
        temporal_patch_size=1,
        prompt_format="processor_chat_template",
        thinking_trace_format="ultra",
        relax_thinking_trace_check=True,
    )
    assert not media
    processor = TemplateProcessor(tokenizer)
    sample.enable_thinking = thinking
    log = _tokenize_nemotron_sample(
        sample,
        messages,
        processor=processor,
        image_token_id=processor.image_token_id,
        prompt_format="processor_chat_template",
    )[0]
    inspect_log(
        processor, sample.messages, sample.tools, thinking, log, case["expected"]
    )


@pytest.mark.parametrize("corruption", ["prefix", "stop", "system", "token"])
def test_independent_oracle_detects_mask_and_token_corruption(tokenizer, corruption):
    from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_tokenization import (
        tokenize_nemotron_conversation,
    )

    processor = TemplateProcessor(tokenizer)
    messages = [
        {"role": "user", "content": "same"},
        {"role": "assistant", "content": "same"},
    ]
    log = tokenize_nemotron_conversation(
        messages,
        processor=processor,
        prompt_format="processor_chat_template",
        skip_chat_template=False,
        train_only_on_last_assistant_turn=False,
        tool_response_as_turn_boundary=False,
        assistant_turn_loss=None,
        enable_thinking=True,
    )[0]
    positions = log["token_loss_mask"].nonzero().flatten().tolist()
    if corruption == "token":
        log["token_ids"][positions[0]] += 1
    elif corruption == "prefix":
        log["token_loss_mask"][positions[0] - 1] = 1
    elif corruption == "stop":
        log["token_loss_mask"][positions[-1]] = 0
    else:
        log["token_loss_mask"][0] = 1
    with pytest.raises(AssertionError):
        inspect_log(processor, messages, None, True, log)


@pytest.mark.parametrize("thinking", [True, False])
@pytest.mark.parametrize("images", [1, 3])
def test_visual_expansion_preserves_exact_text_loss_and_prefix_boundary(
    tokenizer, thinking, images
):
    from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_tokenization import (
        tokenize_nemotron_conversation,
    )
    from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_visual import (
        NemotronVisualPlan,
        _expand_visual_placeholders,
    )

    processor = TemplateProcessor(tokenizer)
    logs = tokenize_nemotron_conversation(
        [
            {"role": "system", "content": "Describe."},
            {
                "role": "user",
                "content": "Look: " + " ".join([COMPACT_IMAGE_PLACEHOLDER] * images),
            },
            {"role": "assistant", "content": "A cat."},
        ],
        processor=processor,
        prompt_format="processor_chat_template",
        skip_chat_template=False,
        train_only_on_last_assistant_turn=False,
        tool_response_as_turn_boundary=False,
        assistant_turn_loss=None,
        enable_thinking=thinking,
    )
    original_ids = logs[0]["token_ids"].tolist()
    original_mask = logs[0]["token_loss_mask"].tolist()
    positions = set(logs[0]["visual_placeholder_positions"])
    width = 64
    plans = [
        NemotronVisualPlan(
            message_index=0,
            media_index=i,
            modality="image",
            patch_sizes=((16, 16),),
            embedding_widths=(width,),
        )
        for i in range(images)
    ]
    _expand_visual_placeholders(logs, plans, image_token_id=processor.image_token_id)
    expected_ids = [
        token
        for i, token in enumerate(original_ids)
        for _ in range(width if i in positions else 1)
    ]
    expected_mask = [
        loss
        for i, loss in enumerate(original_mask)
        for _ in range(width if i in positions else 1)
    ]
    assert logs[0]["token_ids"].tolist() == expected_ids
    assert logs[0]["token_loss_mask"].tolist() == expected_mask
    assert all(
        expected_mask[i] == 0
        for i, t in enumerate(expected_ids)
        if t == processor.image_token_id
    )
    assert (
        tokenizer.decode(
            logs[0]["token_ids"][logs[0]["token_loss_mask"].bool()].tolist()
        )
        == ("</think>" if thinking else "") + "A cat.<|im_end|>"
    )
    assert expected_mask.index(1) == original_mask.index(1) + images * (width - 1)


@pytest.mark.parametrize("thinking", [True, False])
def test_real_tokenizer_skip_template_preserves_materialized_whole(tokenizer, thinking):
    from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_tokenization import (
        tokenize_nemotron_conversation,
    )

    processor = TemplateProcessor(tokenizer)
    context = tokenizer.apply_chat_template(
        [{"role": "system", "content": "SYSTEM"}, {"role": "user", "content": "Q"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=thinking,
    )
    answer = ("</think>" if thinking else "") + "Hola.<|im_end|>"
    logs = tokenize_nemotron_conversation(
        [
            {"role": "user", "content": context},
            {"role": "assistant", "content": answer},
        ],
        processor=processor,
        prompt_format="processor_chat_template",
        skip_chat_template=True,
        train_only_on_last_assistant_turn=False,
        tool_response_as_turn_boundary=False,
        assistant_turn_loss=None,
        enable_thinking=thinking,
    )
    assert logs[0]["token_ids"].tolist() == tokenizer.encode(
        context + answer, add_special_tokens=False
    )
    assert logs[0]["token_loss_mask"].tolist() == [0] * len(
        tokenizer.encode(context, add_special_tokens=False)
    ) + [1] * len(tokenizer.encode(answer, add_special_tokens=False))


def test_history_rewriting_template_is_rejected(tokenizer):
    tokenizer.chat_template = tokenizer.chat_template.replace(
        "set truncate_history_thinking = truncate_history_thinking if truncate_history_thinking is defined else False",
        "set truncate_history_thinking = True",
    )
    with pytest.raises(ValueError, match="rewrites history"):
        encode(
            {
                "messages": [
                    {"role": "user", "content": "Q"},
                    {
                        "role": "assistant",
                        "reasoning_content": "KEEP ME",
                        "content": "A",
                    },
                    {"role": "user", "content": "Q2"},
                    {"role": "assistant", "content": "A2"},
                ]
            },
            tokenizer,
            enable_thinking=True,
        )


@pytest.mark.parametrize("effort", ["medium", "high", "max"])
@pytest.mark.parametrize("thinking", [True, False])
@pytest.mark.parametrize("system", ["", "SYSTEM"])
def test_forge_effort_system_prompt_and_loss_boundaries(
    tokenizer, effort, thinking, system
):
    from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_tokenization import (
        tokenize_nemotron_conversation,
    )

    processor = TemplateProcessor(tokenizer)
    processor.apply_chat_template = partial(
        processor.apply_chat_template, reasoning_effort=effort
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": "A"},
    ]
    log = tokenize_nemotron_conversation(
        messages,
        processor=processor,
        prompt_format="processor_chat_template",
        skip_chat_template=False,
        train_only_on_last_assistant_turn=False,
        tool_response_as_turn_boundary=False,
        assistant_turn_loss=None,
        enable_thinking=thinking,
    )[0]
    expected_system = system
    if thinking:
        if system:
            expected_system += "\n\n"
        expected_system += f"The system is called with `reasoning_effort={effort}`, where `reasoning_effort` indicates how thorough to reason in your thinking trace (excluding the response) and possible values are `medium`, `high`, and `max`."
    rendered = tokenizer.decode(log["token_ids"].tolist())
    assert (
        rendered
        == "<|im_start|>system\n"
        + expected_system
        + "<|im_end|>\n<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\n<think></think>A<|im_end|>\n"
    )
    inspect_log(
        processor,
        messages,
        None,
        thinking,
        log,
        ("</think>" if thinking else "") + "A<|im_end|>",
    )


@pytest.mark.parametrize("effort", ["low", "invalid", None, 3])
def test_forge_template_rejects_invalid_effort(tokenizer, effort):
    from jinja2.exceptions import TemplateError

    with pytest.raises(TemplateError, match="reasoning_effort must be"):
        TemplateProcessor(tokenizer).apply_chat_template(
            [{"role": "user", "content": "Q"}], tokenize=False, reasoning_effort=effort
        )


def test_forge_default_effort_and_tool_definitions(tokenizer):
    processor = TemplateProcessor(tokenizer)
    messages = [{"role": "user", "content": "Q"}]
    tools = [
        {
            "id": "lookup-call",
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    default = processor.apply_chat_template(messages, tools=tools, tokenize=False)
    assert default == processor.apply_chat_template(
        messages, tools=tools, tokenize=False, reasoning_effort="high"
    )
    assert "`reasoning_effort=high`" in default
    assert "<tools>\n<function>\n<name>lookup</name>" in default
    assert "If you choose to call a function ONLY reply" not in default
    assert default.endswith("<|im_end|>\n")


@pytest.mark.parametrize(
    "selected,expected",
    [
        ([True, False], "A<|im_end|>"),
        ([False, True], "B<|im_end|>"),
        ([True, True], "A<|im_end|>B<|im_end|>"),
    ],
)
def test_n4_legacy_format_preserves_explicit_assistant_loss(
    tokenizer, selected, expected
):
    tokenizer.chat_template = (
        "{% for m in messages %}"
        "{{ '<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>\n' }}"
        "{% endfor %}"
    )
    messages = [
        {"role": "user", "content": "First"},
        {"role": "assistant", "content": "A", "train_on_message": selected[0]},
        {"role": "user", "content": "Second"},
        {"role": "assistant", "content": "B", "train_on_message": selected[1]},
    ]
    sample = cook_conversation(
        {
            "__key__": "legacy-explicit-loss",
            "__restore_key__": ("legacy-explicit-loss",),
            "__sources__": (),
            "__subflavors__": {"loss_mask_mode": "explicit_assistant_turns"},
            "json": {"messages": messages},
        }
    )
    log = _tokenize_nemotron_sample(
        sample,
        messages,
        processor=TemplateProcessor(tokenizer),
        prompt_format="nemotron6-moe",
        image_token_id=18,
    )[0]
    whole = tokenizer.apply_chat_template(messages, tokenize=False)
    assert log["token_ids"].tolist() == tokenizer.encode(
        whole, add_special_tokens=False
    )
    supervised = log["token_ids"][log["token_loss_mask"].bool()].tolist()
    assert tokenizer.decode(supervised, clean_up_tokenization_spaces=False) == expected


@pytest.mark.parametrize("spelling", ["<image>", "<img>", "<|image_token|>"])
@pytest.mark.parametrize("thinking", [True, False])
def test_image_token_rename_preserves_full_tokens_and_loss(
    tokenizer, spelling, thinking
):
    """Renaming only ID 18 must not introduce literal opening-wrapper tokens."""
    import json

    from tokenizers import Tokenizer
    from transformers import PreTrainedTokenizerFast

    from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_tokenization import (
        tokenize_nemotron_conversation,
        validate_n4_processor_template,
    )
    from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_visual import (
        COMPACT_IMAGE_PLACEHOLDER,
        NemotronVisualPlan,
        _expand_visual_placeholders,
    )

    state = json.loads(tokenizer.backend_tokenizer.to_str())
    old_spelling = next(k for k, v in state["model"]["vocab"].items() if v == 18)
    del state["model"]["vocab"][old_spelling]
    state["model"]["vocab"][spelling] = 18
    for token in state["added_tokens"]:
        if token["id"] == 18:
            token["content"] = spelling
    renamed = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer.from_str(json.dumps(state)),
        chat_template=tokenizer.chat_template,
        unk_token=tokenizer.unk_token,
    )
    assert renamed.encode(spelling, add_special_tokens=False) == [18]

    def encode_image(active_tokenizer):
        processor = TemplateProcessor(active_tokenizer)
        # Real processors resolve their configured spelling in their constructor.
        processor.image_token_id = 18
        validate_n4_processor_template(processor, enable_thinking=thinking)
        log = tokenize_nemotron_conversation(
            [
                {"role": "user", "content": f"Describe: {COMPACT_IMAGE_PLACEHOLDER}"},
                {"role": "assistant", "content": "A cat."},
            ],
            processor=processor,
            prompt_format="processor_chat_template",
            skip_chat_template=False,
            train_only_on_last_assistant_turn=False,
            tool_response_as_turn_boundary=False,
            assistant_turn_loss=None,
            enable_thinking=thinking,
        )
        position = log[0]["visual_placeholder_positions"][0]
        # No opening <img> wrapper survives before the numeric image slot.
        expected_prefix = active_tokenizer.apply_chat_template(
            [{"role": "user", "content": "Describe: "}],
            tokenize=False,
            enable_thinking=thinking,
        ).removesuffix("<|im_end|>\n")
        assert log[0]["token_ids"][:position].tolist() == active_tokenizer.encode(
            expected_prefix, add_special_tokens=False
        )
        plan = NemotronVisualPlan(
            message_index=0,
            media_index=0,
            modality="image",
            patch_sizes=((16, 16),),
            embedding_widths=(8,),
            row_widths=(4,),
        )
        _expand_visual_placeholders(
            log,
            [plan],
            image_token_id=18,
            image_break_token_id=20,
        )
        ids = log[0]["token_ids"].tolist()
        mask = log[0]["token_loss_mask"].tolist()
        assert ids.count(18) == 8
        assert all(loss == 0 for token, loss in zip(ids, mask) if token == 18)
        target = active_tokenizer.decode([t for t, loss in zip(ids, mask) if loss])
        assert target == ("</think>" if thinking else "") + "A cat.<|im_end|>"
        return ids, mask

    assert encode_image(renamed) == encode_image(tokenizer)


@pytest.mark.parametrize("failure", ["empty_generation", "missing_stop"])
def test_processor_setup_rejects_incompatible_template(tokenizer, failure):
    from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_tokenization import (
        validate_n4_processor_template,
    )

    if failure == "empty_generation":
        tokenizer.chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}"
        error = "nonempty generation prefix"
    else:
        tokenizer.chat_template = tokenizer.chat_template.replace(
            "'<|im_end|>' ~ turn_separator", "'END' ~ turn_separator"
        )
        error = "targets must end"
    with pytest.raises(ValueError, match=error):
        validate_n4_processor_template(
            TemplateProcessor(tokenizer), enable_thinking=True
        )


def auto_thinking_cases():
    """Explicit expected modes and targets, independent of mode detection."""
    return [
        (
            "answer-only",
            [{"role": "assistant", "content": "A"}],
            False,
            ["A<|im_end|>"],
        ),
        (
            "empty-inline",
            [{"role": "assistant", "content": "<think></think>A"}],
            False,
            ["A<|im_end|>"],
        ),
        (
            "whitespace-inline",
            [{"role": "assistant", "content": "<think> \n </think>A"}],
            False,
            ["A<|im_end|>"],
        ),
        (
            "whitespace-field",
            [{"role": "assistant", "content": "A", "reasoning_content": " \n"}],
            False,
            ["A<|im_end|>"],
        ),
        (
            "reasoning-field",
            [{"role": "assistant", "content": "A", "reasoning_content": "R"}],
            True,
            ["R</think>A<|im_end|>"],
        ),
        (
            "mixed-reasoning-first",
            [
                {"role": "assistant", "content": "<think>R</think>A"},
                {"role": "user", "content": "Next"},
                {"role": "assistant", "content": "B"},
            ],
            True,
            ["R</think>A<|im_end|>", "</think>B<|im_end|>"],
        ),
        (
            "mixed-reasoning-last",
            [
                {"role": "assistant", "content": "A"},
                {"role": "assistant", "content": "B", "reasoning_content": "R"},
            ],
            True,
            ["</think>A<|im_end|>", "R</think>B<|im_end|>"],
        ),
        (
            "all-empty-multiturn",
            [
                {"role": "assistant", "content": "A"},
                {"role": "user", "content": "Next"},
                {"role": "assistant", "content": "<think>\n</think>B"},
            ],
            False,
            ["A<|im_end|>", "B<|im_end|>"],
        ),
        (
            "quoted-tags",
            [{"role": "assistant", "content": "Literal <think>R</think>"}],
            False,
            ["Literal <think>R</think><|im_end|>"],
        ),
        (
            "explicit-empty-wins",
            [
                {
                    "role": "assistant",
                    "content": "<think>STALE</think>A",
                    "reasoning_content": "",
                }
            ],
            False,
            ["A<|im_end|>"],
        ),
        (
            "tools-no-reasoning",
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "lookup-call",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": {}},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "lookup-call", "content": "Result"},
                {"role": "assistant", "content": "A"},
            ],
            False,
            [
                "<tool_call>\n<function=lookup>\n</function>\n</tool_call><|im_end|>",
                "A<|im_end|>",
            ],
        ),
    ]


@pytest.mark.parametrize("name,turns,thinking,targets", auto_thinking_cases())
@pytest.mark.parametrize("last_only", [False, True])
def test_auto_thinking_exact_generation_boundaries(
    tokenizer, name, turns, thinking, targets, last_only
):
    from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_tokenization import (
        prepare_n4_conversation_thinking,
        tokenize_nemotron_conversation,
    )

    processor = TemplateProcessor(tokenizer)
    processor.apply_chat_template = partial(
        processor.apply_chat_template, enable_thinking=not thinking
    )
    messages = [
        {"role": "system", "content": "SYSTEM"},
        {"role": "user", "content": "Question"},
        *turns,
    ]
    original = deepcopy(messages)
    log = tokenize_nemotron_conversation(
        messages,
        processor=processor,
        prompt_format="processor_chat_template",
        skip_chat_template=False,
        train_only_on_last_assistant_turn=last_only,
        tool_response_as_turn_boundary=False,
        assistant_turn_loss=None,
    )[0]
    expected = targets[-1] if last_only else "".join(targets)
    ids = log["token_ids"].tolist()
    mask = log["token_loss_mask"].tolist()
    assert tokenizer.decode([t for t, m in zip(ids, mask) if m]) == expected
    normalized, selected = prepare_n4_conversation_thinking(messages)
    assert selected is thinking
    whole = processor.apply_chat_template(
        normalized, tokenize=False, enable_thinking=thinking
    )
    assert tokenizer.encode(whole, add_special_tokens=False) == ids
    assert ("reasoning_effort=high" in whole) is thinking
    if not last_only:
        inspect_log(processor, normalized, None, thinking, log, expected)
    assert messages == original


@pytest.mark.parametrize("has_reasoning", [True, False])
@pytest.mark.parametrize("configured_thinking", [True, False])
def test_source_effort_overrides_bound_default_without_leaking(
    tokenizer, has_reasoning, configured_thinking
):
    """Alternate sources on one worker, including return to the run default."""
    processor = TemplateProcessor(tokenizer)
    processor.apply_chat_template = partial(
        processor.apply_chat_template,
        reasoning_effort="high",
        enable_thinking=configured_thinking,
    )
    payload = {
        "messages": [
            {"role": "system", "content": "SYSTEM"},
            {"role": "user", "content": "Q"},
            {
                "role": "assistant",
                "content": "A",
                "reasoning_content": "WHY" if has_reasoning else "",
            },
            {"role": "user", "content": "Again"},
            {"role": "assistant", "content": "B"},
        ]
    }
    original = deepcopy(payload)
    for effort in ("max", "medium", "high", None, "medium", None):
        flavors = {"skip_chat_template": False}
        if effort is not None:
            flavors["reasoning_effort"] = effort
        sample = cook_conversation(
            {
                "__key__": "effort-test",
                "__restore_key__": ("effort-test",),
                "__sources__": (),
                "__subflavors__": flavors,
                "json": payload,
            }
        )
        messages, media = _render_omni_messages(
            sample,
            temporal_patch_size=1,
            prompt_format="processor_chat_template",
            thinking_trace_format="ultra",
            relax_thinking_trace_check=True,
        )
        assert not media
        log = _tokenize_nemotron_sample(
            sample,
            messages,
            processor=processor,
            image_token_id=processor.image_token_id,
            prompt_format="processor_chat_template",
        )[0]
        thinking = effort is not None or has_reasoning
        expected = "WHY" if has_reasoning else ""
        expected += ("</think>" if thinking else "") + "A<|im_end|>"
        expected += ("</think>" if thinking else "") + "B<|im_end|>"
        result = inspect_log(
            processor,
            sample.messages,
            None,
            thinking,
            log,
            expected,
            reasoning_effort=effort,
        )
        rendered = result["rendered"]
        if thinking:
            assert f"`reasoning_effort={effort or 'high'}`" in rendered
        else:
            assert "reasoning_effort=" not in rendered
        assert payload == original


@pytest.mark.parametrize("effort", ["low", "", "HIGH", 3, False, []])
def test_source_effort_rejects_invalid_values_even_without_reasoning(tokenizer, effort):
    sample = cook_conversation(
        {
            "__key__": "effort-test",
            "__restore_key__": ("effort-test",),
            "__sources__": (),
            "__subflavors__": {"reasoning_effort": effort},
            "json": {
                "messages": [
                    {"role": "user", "content": "Q"},
                    {"role": "assistant", "content": "A"},
                ]
            },
        }
    )
    with pytest.raises(ValueError, match="reasoning_effort must be"):
        _tokenize_nemotron_sample(
            sample,
            sample.messages,
            processor=TemplateProcessor(tokenizer),
            image_token_id=IMAGE_TOKEN_ID,
            prompt_format="processor_chat_template",
        )


@pytest.mark.parametrize("effort", ["medium", "high", "max"])
def test_source_effort_rejects_manual_no_thinking(tokenizer, effort):
    from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_tokenization import (
        tokenize_nemotron_conversation,
    )

    with pytest.raises(ValueError, match="reasoning_effort conflicts"):
        tokenize_nemotron_conversation(
            [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}],
            processor=TemplateProcessor(tokenizer),
            prompt_format="processor_chat_template",
            skip_chat_template=False,
            train_only_on_last_assistant_turn=False,
            tool_response_as_turn_boundary=False,
            assistant_turn_loss=None,
            enable_thinking=False,
            reasoning_effort=effort,
        )


@pytest.mark.parametrize(
    "corruption,error",
    [
        ("plain_chatml", "enable_thinking"),
        ("thinking_always_on", "enable_thinking=False"),
        ("thinking_always_off", "enable_thinking=True"),
        ("effort_ignored", "reasoning_effort"),
        ("efforts_collapsed", "reasoning_effort"),
        ("tools_ignored", "tool definitions"),
        ("tools_ignored_without_thinking", "tool definitions"),
    ],
)
def test_startup_rejects_templates_that_ignore_conditioning(
    tokenizer, corruption, error
):
    if corruption == "plain_chatml":
        tokenizer.chat_template = (
            "{% for m in messages %}"
            "{{ '<|im_start|>' ~ m.role ~ '\\n' ~ m.content ~ '<|im_end|>\\n' }}"
            "{% endfor %}{% if add_generation_prompt %}"
            "{{ '<|im_start|>assistant\\n' }}{% endif %}"
        )
    else:
        overrides = {
            "thinking_always_on": "{% set enable_thinking = true %}",
            "thinking_always_off": "{% set enable_thinking = false %}",
            "effort_ignored": "{% set reasoning_effort = 'high' %}",
            "efforts_collapsed": (
                "{% set reasoning_effort = 'medium' if reasoning_effort == 'medium' else 'high' %}"
            ),
            "tools_ignored": "{% set tools = [] %}",
            "tools_ignored_without_thinking": (
                "{% if enable_thinking is defined and not enable_thinking %}"
                "{% set tools = [] %}{% endif %}"
            ),
        }
        tokenizer.chat_template = overrides[corruption] + tokenizer.chat_template
    with pytest.raises(ValueError, match=error):
        validate_n4_processor_template(
            TemplateProcessor(tokenizer), enable_thinking=None
        )


def test_startup_checks_all_efforts_modes_and_tool_definitions(tokenizer, monkeypatch):
    processor = TemplateProcessor(tokenizer)
    render = processor.apply_chat_template
    calls = []

    def record(messages, **kwargs):
        calls.append(kwargs)
        return render(messages, **kwargs)

    monkeypatch.setattr(processor, "apply_chat_template", record)
    validate_n4_processor_template(processor, enable_thinking=None)
    for thinking in (True, False):
        for effort in ("medium", "high", "max"):
            assert any(
                call.get("enable_thinking") is thinking
                and call.get("reasoning_effort") == effort
                for call in calls
            )
        assert any(
            call.get("enable_thinking") is thinking and call.get("tools")
            for call in calls
        )
    assert all(call["truncate_history_thinking"] is False for call in calls)
