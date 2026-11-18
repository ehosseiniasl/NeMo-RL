# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Real BPE, processor, visual expansion and packing checks for SFT media."""

import copy
import hashlib
import json
import os
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from PIL import Image
from transformers import (
    AutoProcessor,
    AutoTokenizer,
    PixtralImageProcessor,
    PixtralProcessor,
)

pytest.importorskip("megatron.energon")

from nemo_rl.data.energon.multimodal.cookers.generic import cook_conversation
from nemo_rl.data.energon.multimodal.packing import (
    pack_selected_samples,
    prepare_packed_sft_batch,
)
from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_multimodal import (
    Nemotron4MultiModalProcessorAdapter,
    _render_omni_messages,
)
from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_tokenization import (
    LEGACY_RESERVED_MEDIA_TAGS,
    MM_BREAK_MARKER,
    MM_END_MARKER,
    MM_MARKER,
    _encode_processor_text,
    _processor_template_tokens_and_mask,
)
from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_visual import (
    COMPACT_IMAGE_PLACEHOLDER,
    _expand_visual_placeholders,
    _NemotronVisualProcessorAdapter,
    _render_compact_messages,
)
from nemo_rl.data.energon.multimodal.types import (
    CanonicalSFTSample,
    EncodedSFTSample,
    MediaRef,
)
from tools.audit_n4_chat_template import example_cases, inspect_log, template_layout

pytestmark = pytest.mark.mcore
Assets = tuple[PixtralProcessor, Path]
MEDIA_MARKERS = [MM_MARKER, MM_END_MARKER, MM_BREAK_MARKER]

BUDGET = {
    "min_num_patches": 1,
    "max_num_patches": 12100,
    "downsample_factor": 2,
    "video_target_num_patches": 1024,
    "video_maintain_aspect_ratio": False,
}
LITERAL_TEXT = (
    "An SVG <image> </img> <image_break> <img> and a private character \ue000."
)


def pixtral_processor(tokenizer) -> PixtralProcessor:
    """Build the test processor; IDs 18/19/20 keep the tokenizer's spellings."""
    return PixtralProcessor(
        tokenizer=tokenizer,
        image_processor=PixtralImageProcessor(
            size={"longest_edge": 1540}, patch_size={"height": 14, "width": 14}
        ),
        patch_size=14,
        spatial_merge_size=2,
        image_token=tokenizer.convert_ids_to_tokens(18),
        image_end_token=tokenizer.convert_ids_to_tokens(19),
        image_break_token=tokenizer.convert_ids_to_tokens(20),
        chat_template=tokenizer.chat_template,
    )


@pytest.fixture(scope="module")
def assets() -> Iterator[Assets]:
    source = Path(
        os.environ.get("N4_TOKENIZER_PATH")
        or Path(__file__).parent / "assets/n4_forge_v7"
    )
    original = {
        p: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in source.iterdir()
        if p.suffix in {".json", ".jinja"}
    }
    if (source / "processor_config.json").exists():
        processor = AutoProcessor.from_pretrained(source, local_files_only=True)
    else:
        processor = pixtral_processor(
            AutoTokenizer.from_pretrained(source, local_files_only=True)
        )
    yield processor, source
    assert all(
        hashlib.sha256(path.read_bytes()).hexdigest() == value
        for path, value in original.items()
    )


def adapter(
    processor: PixtralProcessor, omni: bool = True
) -> _NemotronVisualProcessorAdapter:
    cls = (
        Nemotron4MultiModalProcessorAdapter if omni else _NemotronVisualProcessorAdapter
    )
    return cls(
        processor=processor,
        max_sequence_length=32768,
        patch_dim=14,
        temporal_patch_size=1,
        prompt_format="processor_chat_template",
        visual_geometry="dynamic",
        dynamic_image_budget=BUDGET,
        video_min_num_frames=2,
        video_max_num_frames=2,
        mimo_role="language",
    )


def sample(
    text: str = "Describe these images.", *, images: int = 0, thinking: bool = True
) -> CanonicalSFTSample:
    refs = [
        MediaRef(
            "image",
            Image.new("RGB", (84, 56), (10, 40, 90)),
            (("width", 84), ("height", 56)),
        )
        for _ in range(images)
    ]
    messages = [
        {"role": "system", "content": "Be precise."},
        {
            "role": "user",
            "content": [{"type": "text", "text": text}]
            + [{"type": "image", "media_index": index} for index in range(images)],
        },
        {"role": "assistant", "content": "Earlier answer.", "train_on_message": False},
        {"role": "user", "content": "Please finish."},
        {"role": "assistant", "content": "Final answer.", "train_on_message": True},
    ]
    if thinking:
        messages[2]["reasoning_content"] = "Earlier reasoning."
        messages[4]["reasoning_content"] = "Final reasoning."
    return CanonicalSFTSample(
        __key__="namespaced",
        __restore_key__=("namespaced",),
        # The encoder honours train_on_message only in explicit per-turn mode.
        __subflavors__={"loss_mask_mode": "explicit_assistant_turns"},
        __sources__=(),
        messages=messages,
        media=refs,
        tools=None,
        enable_thinking=thinking,
    )


def flattened(encoded: EncodedSFTSample) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.cat([m["token_ids"] for m in encoded.message_log]),
        torch.cat([m["token_loss_mask"] for m in encoded.message_log]),
    )


def test_assets_keep_vocabulary_ids_and_stop_config(assets: Assets) -> None:
    processor, source = assets
    state = json.loads((source / "tokenizer.json").read_text())
    assert processor.tokenizer.get_vocab() == state["model"]["vocab"]
    assert processor.image_token_id == 18
    assert processor.tokenizer.encode(
        processor.image_token, add_special_tokens=False
    ) == [18]
    assert processor.tokenizer.convert_tokens_to_ids(processor.image_end_token) == 19
    assert processor.tokenizer.convert_tokens_to_ids(processor.image_break_token) == 20
    encoded, offsets = _encode_processor_text(
        LITERAL_TEXT, processor.tokenizer, media_token_ids={18, 19, 20}
    )
    assert not set(encoded) & {18, 19, 20}
    assert len(encoded) == len(offsets)
    assert processor.tokenizer.decode(encoded) == LITERAL_TEXT
    # A subsequent normal tokenizer call must retain special-token recognition.
    assert processor.tokenizer.encode(
        "<|im_start|>" + processor.image_token, add_special_tokens=False
    ) == [10, 18]


@pytest.mark.parametrize("omni", [False, True])
@pytest.mark.parametrize("thinking", [False, True])
def test_actual_images_preserve_full_tokens_masks_and_packing(
    assets: Assets, omni: bool, thinking: bool
) -> None:
    processor, _ = assets
    active_adapter = adapter(processor, omni)
    payload = sample(images=2, thinking=thinking)
    compact = active_adapter.preencode(payload)
    expected_images = sum(plan.num_embeddings for plan in compact.visual_plans)
    expected_breaks = sum(
        sum(
            width // row - 1
            for width, row in zip(plan.embedding_widths, plan.row_widths)
        )
        for plan in compact.visual_plans
    )
    encoded = active_adapter.postencode(compact)
    ids, mask = flattened(encoded)
    # Independent HF expansion and whole-render tokenization use the original
    # checkpoint strings, rather than the SFT marker/splicing implementation.
    hf_image_ids = processor(
        text=processor.image_token, images=[payload.media[0].value], return_tensors="pt"
    )["input_ids"][0].tolist()
    expected_messages = copy.deepcopy(payload.messages)
    expected_messages[1]["content"] = (
        "Describe these images." + processor.tokenizer.decode(hf_image_ids) * 2
    )
    expected_text = processor.apply_chat_template(
        expected_messages,
        tokenize=False,
        enable_thinking=thinking,
        truncate_history_thinking=False,
    )
    assert ids.tolist() == processor.tokenizer.encode(
        expected_text, add_special_tokens=False
    )
    assert int((ids == 18).sum()) == expected_images
    assert int((ids == 19).sum()) == 2
    assert int((ids == 20).sum()) == expected_breaks
    assert not mask[torch.isin(ids, torch.tensor([18, 19, 20]))].any()
    expected_target = (
        "Final reasoning.</think>" if thinking else ""
    ) + "Final answer.<|im_end|>"
    assert processor.tokenizer.decode(ids[mask.bool()].tolist()) == expected_target
    assert encoded.length == encoded.packing_cost == len(ids)
    packed = pack_selected_samples(
        [encoded, copy.deepcopy(encoded)],
        pack_capacity=32768,
        sequence_length_pad_multiple=1,
    )
    batch = prepare_packed_sft_batch(
        [packed],
        tokenizer=processor.tokenizer,
        only_unmask_final=False,
        loss_mask_mode="precomputed",
    )
    assert torch.equal(batch["input_ids"][0, : 2 * len(ids)], ids.repeat(2))
    assert torch.equal(batch["token_mask"][0, : 2 * len(ids)], mask.repeat(2))


@pytest.mark.parametrize(
    "field,thinking",
    [
        (field, thinking)
        for field in [
            "content",
            "answer",
            "system",
            "reasoning",
            "tool_description",
            "tool_arguments",
            "tool_result",
            "tool_parameter_key",
        ]
        for thinking in (True, False)
        if thinking or field != "reasoning"
    ],
)
@pytest.mark.parametrize("images", [0, 1])
def test_literal_image_and_unicode_are_ordinary_text_in_all_fields(
    assets: Assets, field: str, thinking: bool, images: int
) -> None:
    processor, _ = assets
    payload = sample(images=images, thinking=thinking)
    function = {
        "name": "inspect",
        "description": "Inspect",
        "parameters": {"type": "object", "properties": {}},
    }
    payload.tools = [{"type": "function", "function": function}]
    if field == "content":
        payload.messages[1]["content"][0]["text"] = LITERAL_TEXT
    elif field == "answer":
        payload.messages[4]["content"] = LITERAL_TEXT
    elif field == "system":
        payload.messages[0]["content"] = LITERAL_TEXT
    elif field == "reasoning":
        payload.messages[4]["reasoning_content"] = LITERAL_TEXT
    elif field == "tool_description":
        function["description"] = LITERAL_TEXT
    elif field == "tool_parameter_key":
        function["parameters"]["properties"][LITERAL_TEXT] = {"type": "string"}
    else:
        payload.messages[2]["tool_calls"] = [
            {
                "id": "call1",
                "type": "function",
                "function": {
                    "name": "inspect",
                    "arguments": {
                        "text": LITERAL_TEXT if field == "tool_arguments" else "inspect"
                    },
                },
            }
        ]
        payload.messages.insert(
            3,
            {
                "role": "tool",
                "tool_call_id": "call1",
                "content": LITERAL_TEXT if field == "tool_result" else "OK",
            },
        )
    active = adapter(processor)
    compact = active.preencode(payload)
    assert len(compact.message_log[0]["visual_placeholder_positions"]) == images
    encoded = active.postencode(compact)
    ids, mask = flattened(encoded)
    assert LITERAL_TEXT in processor.tokenizer.decode(ids.tolist())
    assert int((ids == 19).sum()) == images
    assert int((ids == 18).sum()) == sum(
        plan.num_embeddings for plan in compact.visual_plans
    )
    assert not mask[torch.isin(ids, torch.tensor([18, 19, 20]))].any()
    reasoning = LITERAL_TEXT if field == "reasoning" else "Final reasoning."
    answer = LITERAL_TEXT if field == "answer" else "Final answer."
    expected_target = (
        (reasoning + "</think>" if thinking else "") + answer + "<|im_end|>"
    )
    assert processor.tokenizer.decode(ids[mask.bool()].tolist()) == expected_target


@pytest.mark.parametrize("spelling", MEDIA_MARKERS)
@pytest.mark.parametrize(
    "field", ["content", "reasoning", "tool_description", "tool_parameter_key"]
)
def test_source_text_cannot_forge_new_visual_controls(
    assets: Assets, spelling: str, field: str
) -> None:
    payload = sample(images=1)
    if field == "content":
        payload.messages[1]["content"][0]["text"] = spelling
    elif field == "reasoning":
        payload.messages[4]["reasoning_content"] = spelling
    else:
        function = {
            "name": "inspect",
            "description": spelling if field == "tool_description" else "Inspect",
            "parameters": {
                "type": "object",
                "properties": {spelling: {"type": "string"}}
                if field == "tool_parameter_key"
                else {},
            },
        }
        payload.tools = [{"type": "function", "function": function}]
    with pytest.raises(ValueError, match="literal"):
        adapter(assets[0]).preencode(payload)


def test_hf_processor_and_template_remain_unchanged(assets: Assets) -> None:
    processor = assets[0]
    messages = [
        {
            "role": "user",
            "content": [{"type": "text", "text": "Describe."}, {"type": "image"}],
        }
    ]
    rendered = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    assert rendered.count(processor.image_token) == 1
    assert "<image>" not in rendered
    output = processor(
        text=rendered, images=[Image.new("RGB", (84, 56))], return_tensors="pt"
    )
    ids = output["input_ids"][0]
    assert int((ids == 18).sum()) == 6
    assert int((ids == 19).sum()) == 1
    assert int((ids == 20).sum()) == 1


@pytest.mark.parametrize("omni", [False, True])
def test_video_frame_expansion_preserves_tokens_and_masks(
    assets: Assets, omni: bool
) -> None:
    processor, _ = assets
    payload = sample()
    payload.messages[1]["content"].append({"type": "video", "media_index": 0})
    payload.media = [
        MediaRef(
            "video",
            b"not decoded during planning",
            (
                ("video_width", 84),
                ("video_height", 56),
                ("video_duration", 2.0),
                ("video_num_frames", 4),
            ),
        )
    ]
    new_compact = adapter(processor, omni).preencode(payload)
    assert len(new_compact.message_log[0]["visual_placeholder_positions"]) == 2
    assert len(new_compact.visual_plans[0].embedding_widths) == 2
    # Use production frame expansion without decoding the video payload.
    _expand_visual_placeholders(
        new_compact.message_log,
        new_compact.visual_plans,
        image_token_id=18,
        image_break_token_id=20,
    )
    ids, mask = flattened(new_compact)
    assert int((ids == 18).sum()) == sum(
        p.num_embeddings for p in new_compact.visual_plans
    )
    assert int((ids == 19).sum()) == 2
    assert not mask[torch.isin(ids, torch.tensor([18, 19, 20]))].any()


@pytest.mark.parametrize(
    "thinking,case",
    [
        (thinking, case)
        for thinking in (True, False)
        for case in example_cases(thinking)
    ],
)
def test_original_assets_whole_render_and_generation_boundaries(
    assets: Assets, thinking: bool, case: dict
) -> None:
    processor = assets[0]
    cooked = cook_conversation(
        {
            "__key__": "whole-render",
            "__restore_key__": ("whole-render",),
            "__sources__": (),
            "__subflavors__": {},
            "json": copy.deepcopy(case["payload"]),
        }
    )
    cooked.enable_thinking = thinking
    encoded = adapter(processor).preencode(cooked)
    inspect_log(
        processor,
        cooked.messages,
        cooked.tools,
        thinking,
        encoded.message_log[0],
        case["expected"],
    )


@pytest.mark.parametrize("inline", [False, True])
def test_history_thinking_is_retained_unless_truncation_is_requested(
    assets: Assets, inline: bool
) -> None:
    processor, _ = assets
    payload = sample()
    payload.messages[2]["train_on_message"] = True
    for index, reasoning, answer in [
        (2, "PRIOR_REASONING", " First answer. \n"),
        (4, "CURRENT_REASONING", " Final answer. \n"),
    ]:
        payload.messages[index]["content"] = answer
        payload.messages[index]["reasoning_content"] = reasoning
        if inline:
            payload.messages[index].pop("reasoning_content")
            payload.messages[index]["content"] = f"<think>{reasoning}</think>{answer}"
    kwargs = {"tokenize": False, "enable_thinking": True}
    default = processor.apply_chat_template(payload.messages, **kwargs)
    kept = processor.apply_chat_template(
        payload.messages, truncate_history_thinking=False, **kwargs
    )
    truncated = processor.apply_chat_template(
        payload.messages, truncate_history_thinking=True, **kwargs
    )
    assert default == kept
    assert "PRIOR_REASONING" in kept and "CURRENT_REASONING" in kept
    assert "PRIOR_REASONING" not in truncated and "CURRENT_REASONING" in truncated
    assert " First answer. \n<|im_end|>\n" in kept
    assert " First answer. \n<|im_end|>\n" in truncated
    encoded = adapter(processor).preencode(payload)
    expected = (
        "PRIOR_REASONING</think> First answer. \n<|im_end|>"
        "CURRENT_REASONING</think> Final answer. \n<|im_end|>"
    )
    inspect_log(
        processor, payload.messages, None, True, encoded.message_log[0], expected
    )


def test_empty_structured_system_has_no_spurious_blank_lines(assets: Assets) -> None:
    processor, _ = assets
    payload = sample()
    payload.messages[0]["content"] = [{"type": "text", "text": ""}]
    rendered = processor.apply_chat_template(
        payload.messages, tokenize=False, enable_thinking=True
    )
    assert rendered.startswith("<|im_start|>system\nThe system is called")
    encoded = adapter(processor).preencode(payload)
    assert processor.tokenizer.decode(flattened(encoded)[0].tolist()) == rendered


class _RewritingProcessor:
    """Wrap a processor and rewrite the text its chat template renders."""

    def __init__(self, processor, rewrite):
        self._processor = processor
        self._rewrite = rewrite

    def __getattr__(self, name):
        return getattr(self._processor, name)

    def apply_chat_template(self, *args, **kwargs):
        return self._rewrite(self._processor.apply_chat_template(*args, **kwargs))


@pytest.mark.parametrize("renderer", [_render_compact_messages, _render_omni_messages])
@pytest.mark.parametrize("prompt_format", ["nemotron6-moe", "nemotron-h-5p5-reasoning"])
@pytest.mark.parametrize("spelling", LEGACY_RESERVED_MEDIA_TAGS)
@pytest.mark.parametrize("field", ["content", "reasoning"])
def test_legacy_prompt_formats_still_reject_legacy_image_text(
    renderer, prompt_format: str, spelling: str, field: str
) -> None:
    # Legacy formats encode prose with tokenizer.encode, where a legacy N4
    # vocabulary turns "<image>" into the image token with no attached media.
    payload = sample(images=1)
    if field == "content":
        payload.messages[1]["content"][0]["text"] = f"An SVG {spelling} tag."
    else:
        payload.messages[4]["reasoning_content"] = f"An SVG {spelling} tag."
    options = {
        "temporal_patch_size": 1,
        "thinking_trace_format": "normalized",
        "relax_thinking_trace_check": False,
    }
    with pytest.raises(ValueError, match="literal"):
        renderer(copy.deepcopy(payload), prompt_format=prompt_format, **options)
    # The relaxed rule applies to the processor chat-template path only.
    messages, occurrences = renderer(
        copy.deepcopy(payload), prompt_format="processor_chat_template", **options
    )
    assert len(occurrences) == 1
    if field == "content":
        texts = [part["text"] for part in messages[1]["content"]]
        assert f"An SVG {spelling} tag." in texts


@pytest.mark.parametrize("rewrite", ["none", "drop_end", "bare_marker"])
def test_image_end_token_comes_from_processor(assets: Assets, rewrite: str) -> None:
    processor, _ = assets
    end_id = processor.tokenizer.convert_tokens_to_ids(processor.image_end_token)
    assert end_id == 19
    # "</img>" in prose after the image must stay text.
    messages = [
        {"role": "user", "content": f"Look {COMPACT_IMAGE_PLACEHOLDER} </img> now."},
        {"role": "assistant", "content": "OK"},
    ]
    rewrites = {
        "none": lambda text: text,
        # A template that rewrites the synthetic placeholder leaves a bare image
        # token. Its "</img>" text must not stand in for the processor end token.
        "drop_end": lambda text: text.replace(
            COMPACT_IMAGE_PLACEHOLDER, f"<img>{MM_MARKER}"
        ),
        "bare_marker": lambda text: text.replace(COMPACT_IMAGE_PLACEHOLDER, MM_MARKER),
    }
    wrapped = _RewritingProcessor(processor, rewrites[rewrite])
    options = {
        "train_only_on_last_assistant_turn": False,
        "assistant_turn_loss": None,
        "enable_thinking": False,
    }
    if rewrite != "none":
        with pytest.raises(ValueError, match="image_end_token"):
            _processor_template_tokens_and_mask(messages, wrapped, **options)
        return
    tokens, mask, positions = _processor_template_tokens_and_mask(
        messages, wrapped, **options
    )
    ids = tokens.tolist()
    assert positions == [ids.index(18)]
    assert ids[positions[0] + 1] == end_id
    assert ids.count(end_id) == 1 and 20 not in ids
    assert "</img> now." in processor.tokenizer.decode(ids)
    assert not mask[positions[0] : positions[0] + 2].any()


FIXTURE_DIR = Path(__file__).parent / "assets"
# Pre-V7 N4 checkpoints (for example the 1014 MIMO SSA checkpoint) spell IDs
# 18/19/20 this way and mark added IDs 12-29 as special tokens.
LEGACY_SPELLINGS = {18: "<img>", 19: "</img>", 20: "<image_break>"}


@pytest.fixture(scope="module")
def legacy_spelled(tmp_path_factory) -> PixtralProcessor:
    """Fixture vocabulary with the pre-V7 spelling of the visual tokens.

    With this vocabulary, plain tokenization of prose "<img>" gives ID 18. So
    only this vocabulary runs the split_special_tokens branch of
    _encode_processor_text.
    """
    source = FIXTURE_DIR / "n4_forge_v7"
    target = tmp_path_factory.mktemp("n4_legacy_spelled")
    state = json.loads((source / "tokenizer.json").read_text())
    vocab = state["model"]["vocab"]
    assert not set(LEGACY_SPELLINGS.values()) & set(vocab)
    for token in state["added_tokens"]:
        if 12 <= token["id"] <= 29:
            token["special"] = True
        if token["id"] in LEGACY_SPELLINGS:
            token["content"] = LEGACY_SPELLINGS[token["id"]]
    for key, value in list(vocab.items()):
        if value in LEGACY_SPELLINGS:
            del vocab[key]
            vocab[LEGACY_SPELLINGS[value]] = value
    (target / "tokenizer.json").write_text(json.dumps(state))
    for name in ("tokenizer_config.json", "chat_template.jinja"):
        shutil.copy(source / name, target / name)
    tokenizer = AutoTokenizer.from_pretrained(target, local_files_only=True)
    processor = pixtral_processor(tokenizer)
    assert processor.image_token == "<img>"
    assert processor.image_end_token == "</img>"
    assert tokenizer.encode("<img></img>", add_special_tokens=False) == [18, 19]
    return processor


def test_legacy_spelled_visual_tags_in_prose_stay_text(
    legacy_spelled: PixtralProcessor,
) -> None:
    tokenizer = legacy_spelled.tokenizer
    plain = tokenizer(LITERAL_TEXT, add_special_tokens=False)["input_ids"]
    # Plain encoding forges media IDs, so the re-encode branch must run.
    assert {18, 19, 20} <= set(plain)
    encoded, offsets = _encode_processor_text(
        LITERAL_TEXT, tokenizer, media_token_ids={18, 19, 20}
    )
    assert not set(encoded) & {18, 19, 20}
    assert len(encoded) == len(offsets)
    assert all(0 <= a <= b <= len(LITERAL_TEXT) for a, b in offsets)
    assert tokenizer.decode(encoded) == LITERAL_TEXT
    # split_special_tokens must apply to that one call only. If it stayed set,
    # later chat delimiters would encode as BPE pieces.
    assert tokenizer.encode("<|im_start|>", add_special_tokens=False) == [10]
    assert tokenizer.encode("<|im_start|><img></img>", add_special_tokens=False) == [
        10,
        18,
        19,
    ]


@pytest.mark.parametrize("omni", [False, True])
def test_legacy_spelled_processor_keeps_literal_tags_as_text(
    legacy_spelled: PixtralProcessor, omni: bool
) -> None:
    tokenizer = legacy_spelled.tokenizer
    active = adapter(legacy_spelled, omni)
    compact = active.preencode(sample(LITERAL_TEXT, images=1))
    encoded = active.postencode(compact)
    ids, mask = flattened(encoded)
    plan = compact.visual_plans[0]
    expected_breaks = sum(
        width // row - 1 for width, row in zip(plan.embedding_widths, plan.row_widths)
    )
    # All media IDs come from the one image. The prose adds none.
    assert int((ids == 18).sum()) == plan.num_embeddings
    assert int((ids == 19).sum()) == 1
    assert int((ids == 20).sum()) == expected_breaks
    assert LITERAL_TEXT in tokenizer.decode(ids.tolist())
    assert not mask[torch.isin(ids, torch.tensor([18, 19, 20]))].any()
    assert (
        tokenizer.decode(ids[mask.bool()].tolist())
        == "Final reasoning.</think>Final answer.<|im_end|>"
    )
    assert tokenizer.encode("<|im_start|>", add_special_tokens=False) == [10]


@pytest.fixture(scope="module")
def forge5223() -> PixtralProcessor:
    """Fixture vocabulary with the older Forge !5223 chat template."""
    tokenizer = AutoTokenizer.from_pretrained(
        FIXTURE_DIR / "n4_forge_v7", local_files_only=True
    )
    tokenizer.chat_template = (
        FIXTURE_DIR / "n4_forge_5223" / "chat_template.jinja"
    ).read_text()
    return pixtral_processor(tokenizer)


def test_audit_detects_template_layout(
    assets: Assets, forge5223: PixtralProcessor
) -> None:
    assert template_layout(forge5223) == "!5223"
    if not os.environ.get("N4_TOKENIZER_PATH"):
        assert template_layout(assets[0]) == "!6136"
    with pytest.raises(ValueError, match="layout"):
        template_layout(_RewritingProcessor(assets[0], lambda text: text + "x"))
    with pytest.raises(ValueError, match="layout"):
        example_cases(True, "!9999")


@pytest.mark.parametrize(
    "thinking,case",
    [
        (thinking, case)
        for thinking in (True, False)
        for case in example_cases(thinking, "!5223")
    ],
    ids=[
        f"{thinking}-{case['name']}"
        for thinking in (True, False)
        for case in example_cases(thinking, "!5223")
    ],
)
def test_audit_accepts_forge_5223_layout(
    forge5223: PixtralProcessor, thinking: bool, case: dict
) -> None:
    # The encoder accepts both layouts, so the audit oracle must accept both.
    cooked = cook_conversation(
        {
            "__key__": "whole-render-5223",
            "__restore_key__": ("whole-render-5223",),
            "__sources__": (),
            "__subflavors__": {},
            "json": copy.deepcopy(case["payload"]),
        }
    )
    cooked.enable_thinking = thinking
    encoded = adapter(forge5223).preencode(cooked)
    inspect_log(
        forge5223,
        cooked.messages,
        cooked.tools,
        thinking,
        encoded.message_log[0],
        case["expected"],
    )


def test_audit_checks_the_turn_newline_of_its_layout(assets: Assets) -> None:
    processor = assets[0]
    case = next(
        case
        for case in example_cases(True, template_layout(processor))
        if any(message.get("tool_calls") for message in case["payload"]["messages"])
    )
    cooked = cook_conversation(
        {
            "__key__": "turn-newline",
            "__restore_key__": ("turn-newline",),
            "__sources__": (),
            "__subflavors__": {},
            "json": copy.deepcopy(case["payload"]),
        }
    )
    cooked.enable_thinking = True
    log = adapter(processor).preencode(cooked).message_log[0]
    # Plain turns keep the "\n", so the layout is still detected as !6136, but
    # a render that ends at a tool-call turn loses it.
    drops_tool_turn_newline = _RewritingProcessor(
        processor,
        lambda text: text[:-1] if text.endswith("</tool_call><|im_end|>\n") else text,
    )
    assert template_layout(drops_tool_turn_newline) == template_layout(processor)
    with pytest.raises(AssertionError):
        inspect_log(drops_tool_turn_newline, cooked.messages, cooked.tools, True, log)


def test_audit_rejects_turns_without_a_newline(assets: Assets) -> None:
    # Detected as !5223 (no newline at the end), so only the turn check catches it.
    processor = _RewritingProcessor(
        assets[0], lambda text: text.replace("<|im_end|>\n", "<|im_end|>")
    )
    case = next(
        case
        for case in example_cases(True, "!6136")
        if len(case["payload"]["messages"]) > 2
    )
    cooked = cook_conversation(
        {
            "__key__": "no-turn-newline",
            "__restore_key__": ("no-turn-newline",),
            "__sources__": (),
            "__subflavors__": {},
            "json": copy.deepcopy(case["payload"]),
        }
    )
    cooked.enable_thinking = True
    log = adapter(processor).preencode(cooked).message_log[0]
    with pytest.raises(AssertionError, match="not separated by a newline"):
        inspect_log(processor, cooked.messages, cooked.tools, True, log)


@pytest.mark.parametrize("images", [0, 1])
def test_reserved_tag_split_across_text_parts_is_named(
    assets: Assets, images: int
) -> None:
    payload = sample(images=images)
    payload.messages[1]["content"] = [
        {"type": "text", "text": "x <nemo:i"},
        {"type": "text", "text": "mg> y"},
        *payload.messages[1]["content"][1:],
    ]
    with pytest.raises(ValueError, match="split across text parts"):
        adapter(assets[0]).preencode(payload)


def test_processor_without_an_image_end_token_fails_at_startup(
    assets: Assets,
) -> None:
    processor = pixtral_processor(assets[0].tokenizer)
    processor.image_end_token = None
    with pytest.raises(ValueError, match="image_end_token"):
        adapter(processor)
