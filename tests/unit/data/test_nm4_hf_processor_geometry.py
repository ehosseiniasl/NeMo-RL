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

import json
from pathlib import Path

import pytest

pytest.importorskip("megatron.energon")

import torch
from PIL import Image
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast
from transformers.models.pixtral.image_processing_pixtral import PixtralImageProcessor
from transformers.models.pixtral.processing_pixtral import PixtralProcessor

from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_tokenization import (
    _processor_image_token_id,
)
from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_visual import (
    COMPACT_IMAGE_PLACEHOLDER,
    _expand_visual_placeholders,
    _NemotronVisualProcessorAdapter,
    _video_prompt,
    _VideoSelection,
    _visual_unit_frames,
)
from nemo_rl.data.energon.multimodal.types import MediaRef


@pytest.fixture
def processor() -> PixtralProcessor:
    assets = Path(__file__).parent / "assets" / "n4_forge_v7"
    config = json.loads((assets / "tokenizer.json").read_text())
    # Exercise a checkpoint's alternate image spellings with the same N4 IDs.
    vocab = config["model"]["vocab"]
    by_id = {index: spelling for spelling, index in vocab.items()}
    aliases = {by_id[18]: "<img>", by_id[19]: "</img>", by_id[20]: "<img_break>"}
    for original, alias in aliases.items():
        vocab[alias] = vocab.pop(original)
    for token in config["added_tokens"]:
        token["content"] = aliases.get(token["content"], token["content"])
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer.from_str(json.dumps(config)),
        unk_token="<unk>",
        chat_template=(assets / "chat_template.jinja").read_text(),
    )
    return PixtralProcessor(
        image_processor=PixtralImageProcessor(
            size={"longest_edge": 448}, patch_size={"height": 14, "width": 14}
        ),
        tokenizer=tokenizer,
        chat_template=tokenizer.chat_template,
        patch_size=14,
        spatial_merge_size=2,
        image_token="<img>",
        image_break_token="<img_break>",
        image_end_token="</img>",
    )


@pytest.mark.parametrize("width,height", [(449, 1), (1, 449)])
def test_hf_plan_rejects_empty_grid(
    processor: PixtralProcessor, width: int, height: int
) -> None:
    adapter = _NemotronVisualProcessorAdapter(
        processor=processor,
        max_sequence_length=524288,
        patch_dim=14,
        temporal_patch_size=1,
        prompt_format="processor_chat_template",
        visual_geometry="hf",
    )
    ref = MediaRef(
        "image",
        Image.new("RGB", (width, height)),
        (("width", width), ("height", height)),
    )
    with pytest.raises(ValueError, match="no full patch row"):
        adapter._plan_visual_occurrences(
            [(0, ref)],
            video_selections={},
            num_tokens_available=524288,
            data_augment=False,
        )


def test_default_dynamic_geometry_retains_template_validation(
    processor: PixtralProcessor,
) -> None:
    adapter = _NemotronVisualProcessorAdapter(
        processor=processor,
        max_sequence_length=524288,
        patch_dim=14,
        temporal_patch_size=1,
        prompt_format="processor_chat_template",
    )
    image = Image.new("RGB", (1920, 1080))
    ref = MediaRef("image", image, (("width", 1920), ("height", 1080)))
    (plan,) = adapter._plan_visual_occurrences(
        [(0, ref)],
        video_selections={},
        num_tokens_available=524288,
        data_augment=False,
    )
    # The default uses the pre-1029 patch budget rather than HF's longest_edge.
    assert plan.patch_sizes == ((138, 78),)

    processor.chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}"
    with pytest.raises(ValueError, match="nonempty generation prefix"):
        _NemotronVisualProcessorAdapter(
            processor=processor,
            max_sequence_length=524288,
            patch_dim=14,
            temporal_patch_size=1,
            prompt_format="processor_chat_template",
        )


@pytest.mark.parametrize("patch,merge,temporal", [(16, 2, 1), (14, 1, 1), (16, 2, 2)])
def test_hf_bad_config_fails_at_construction(
    processor: PixtralProcessor, patch: int, merge: int, temporal: int
) -> None:
    processor.spatial_merge_size = merge
    with pytest.raises(ValueError, match="matching patches"):
        _NemotronVisualProcessorAdapter(
            processor=processor,
            max_sequence_length=524288,
            patch_dim=patch,
            temporal_patch_size=temporal,
            prompt_format="processor_chat_template",
            visual_geometry="hf",
        )


@pytest.mark.parametrize(
    "width,height", [(1, 1), (448, 1), (28, 28), (50, 35), (448, 448)]
)
def test_hf_plan_matches_processor_tokens(
    processor: PixtralProcessor, width: int, height: int
) -> None:
    adapter = _NemotronVisualProcessorAdapter(
        processor=processor,
        max_sequence_length=524288,
        patch_dim=14,
        temporal_patch_size=1,
        prompt_format="processor_chat_template",
        visual_geometry="hf",
    )
    image = Image.new("RGB", (width, height))
    ref = MediaRef("image", image, (("width", width), ("height", height)))
    (plan,) = adapter._plan_visual_occurrences(
        [(0, ref)],
        video_selections={},
        num_tokens_available=524288,
        data_augment=False,
    )
    assert plan.num_visual_tokens > 0
    expected = processor(
        text=processor.image_token, images=[image], return_tensors="pt"
    )
    ids = processor.tokenizer
    log = [
        {
            "token_ids": torch.tensor(
                [
                    ids.convert_tokens_to_ids("<img>"),
                    ids.convert_tokens_to_ids("</img>"),
                ]
            ),
            "token_loss_mask": torch.zeros(2, dtype=torch.long),
            "visual_placeholder_positions": [0],
        }
    ]
    _expand_visual_placeholders(
        log,
        [plan],
        image_token_id=adapter._image_token_id,
        image_break_token_id=adapter._image_break_token_id,
    )
    assert log[0]["token_ids"].tolist() == expected["input_ids"][0].tolist()
    assert adapter._image_break_token_id == ids.convert_tokens_to_ids("<img_break>")


def test_legacy_token_and_format_remain_unchanged(processor: PixtralProcessor) -> None:
    # A legacy NM4 export declares "<image>"; its processor resolves the id at
    # construction, which is what the shared helper reads.
    processor.tokenizer.add_special_tokens({"additional_special_tokens": ["<image>"]})
    processor.image_token = "<image>"
    processor.image_token_id = processor.tokenizer.convert_tokens_to_ids("<image>")
    adapter = _NemotronVisualProcessorAdapter(
        processor=processor,
        max_sequence_length=524288,
        patch_dim=14,
        temporal_patch_size=1,
        prompt_format="nemotron6-moe",
    )
    assert adapter._image_token_id == _processor_image_token_id(processor)
    assert adapter._image_token_id == processor.image_token_id != 18
    assert adapter._image_break_token_id is None


def test_invalid_image_token_fails_at_construction(processor: PixtralProcessor) -> None:
    # A processor caches unk when its own token lookup fails; the adapter has to
    # reject that at construction rather than scan the prompt for unk and find
    # nothing.
    processor.image_token = "not_in_vocab"
    processor.image_token_id = processor.tokenizer.unk_token_id
    with pytest.raises(ValueError, match="image_token_id"):
        _NemotronVisualProcessorAdapter(
            processor=processor,
            max_sequence_length=524288,
            patch_dim=14,
            temporal_patch_size=1,
            prompt_format="nemotron6-moe",
        )


def _hf_adapter(
    processor: PixtralProcessor, temporal: int
) -> _NemotronVisualProcessorAdapter:
    return _NemotronVisualProcessorAdapter(
        processor=processor,
        max_sequence_length=524288,
        patch_dim=14,
        temporal_patch_size=temporal,
        prompt_format="processor_chat_template",
        visual_geometry="hf",
    )


def _video_ref(width: int, height: int) -> MediaRef:
    return MediaRef("video", b"", (("video_width", width), ("video_height", height)))


def _selection(frames: int) -> _VideoSelection:
    return _VideoSelection(
        timestamps=tuple(0.25 + 0.5 * frame for frame in range(frames)),
        aug_scale_frames_up=1.0,
    )


def _one_image_tokens(processor: PixtralProcessor, width: int, height: int) -> list:
    expected = processor(
        text=processor.image_token,
        images=[Image.new("RGB", (width, height))],
        return_tensors="pt",
    )
    return expected["input_ids"][0].tolist()


def _compact_log(processor: PixtralProcessor, placeholders: int) -> list[dict]:
    """One message: a text token, then ``<img></img>`` per placeholder."""
    ids = processor.tokenizer
    image, end = ids.convert_tokens_to_ids("<img>"), ids.convert_tokens_to_ids("</img>")
    tokens, positions = [0], []
    for _ in range(placeholders):
        positions.append(len(tokens))
        tokens.extend([image, end])
    return [
        {
            "token_ids": torch.tensor(tokens),
            "token_loss_mask": torch.zeros(len(tokens), dtype=torch.long),
            "visual_placeholder_positions": positions,
        }
    ]


@pytest.mark.parametrize("temporal", [1, 2])
def test_hf_video_plan_has_one_width_per_tubelet(
    processor: PixtralProcessor, temporal: int
) -> None:
    """A video of n frames: n patch sizes and timestamps, n/T output widths."""
    adapter = _hf_adapter(processor, temporal)
    frames = 8
    ref = _video_ref(448, 224)
    selection = _selection(frames)
    (plan,) = adapter._plan_visual_occurrences(
        [(0, ref)],
        video_selections={0: selection},
        num_tokens_available=524288,
        data_augment=False,
    )
    tubelets = frames // temporal
    assert plan.num_frames == frames
    assert plan.frame_timestamps == selection.timestamps
    # 448 x 224 is 32 x 16 patches of 14 and 16 x 8 rows after the 2 x 2 merge.
    assert plan.patch_sizes == ((32, 16),) * frames
    assert plan.embedding_widths == (16 * 8,) * tubelets
    assert plan.row_widths == (16,) * tubelets
    assert plan.num_visual_tokens == tubelets * (16 * 8 + 8 - 1)
    assert _visual_unit_frames(plan, temporal) == temporal
    # The version-2 prompt has one <img> block per tubelet.
    prompt, _ = _video_prompt(
        ref, temporal_patch_size=temporal, frame_timestamps=selection.timestamps
    )
    assert prompt.count(COMPACT_IMAGE_PLACEHOLDER) == tubelets
    assert prompt.count("\n") == tubelets + 1
    # Each block expands to the processor's tokens for one frame.
    log = _compact_log(processor, tubelets)
    _expand_visual_placeholders(
        log,
        [plan],
        image_token_id=adapter._image_token_id,
        image_break_token_id=adapter._image_break_token_id,
    )
    assert (
        log[0]["token_ids"].tolist()
        == [0] + _one_image_tokens(processor, 448, 224) * tubelets
    )


def test_hf_video_plan_rejects_a_partial_tubelet(processor: PixtralProcessor) -> None:
    adapter = _hf_adapter(processor, 2)
    with pytest.raises(ValueError, match="not divisible by temporal_patch_size"):
        adapter._plan_visual_occurrences(
            [(0, _video_ref(448, 224))],
            video_selections={0: _selection(3)},
            num_tokens_available=524288,
            data_augment=False,
        )


@pytest.mark.parametrize("temporal", [1, 2])
def test_hf_mixed_images_and_video_cost_matches_expansion(
    processor: PixtralProcessor, temporal: int
) -> None:
    """The packing cost of a mixed sample equals its expanded length."""
    adapter = _hf_adapter(processor, temporal)
    image = MediaRef("image", b"", (("width", 448), ("height", 448)))
    small = MediaRef("image", b"", (("width", 56), ("height", 28)))
    occurrences = [(0, image), (0, _video_ref(224, 224)), (0, small)]
    plans = adapter._plan_visual_occurrences(
        occurrences,
        video_selections={1: _selection(4)},
        num_tokens_available=524288,
        data_augment=False,
    )
    assert [len(plan.embedding_widths) for plan in plans] == [1, 4 // temporal, 1]
    assert [plan.num_frames for plan in plans] == [1, 4, 1]
    placeholders = sum(len(plan.embedding_widths) for plan in plans)
    log = _compact_log(processor, placeholders)
    length = len(log[0]["token_ids"])
    _expand_visual_placeholders(
        log,
        plans,
        image_token_id=adapter._image_token_id,
        image_break_token_id=adapter._image_break_token_id,
    )
    expanded = log[0]["token_ids"]
    # preencode's packing cost: length + visual tokens - compact placeholders.
    visual_tokens = sum(plan.num_visual_tokens for plan in plans)
    assert len(expanded) == length + visual_tokens - placeholders
    assert int((expanded == adapter._image_token_id).sum()) == sum(
        plan.num_embeddings for plan in plans
    )
    assert expanded[1:].tolist() == (
        _one_image_tokens(processor, 448, 448)
        + _one_image_tokens(processor, 224, 224) * (4 // temporal)
        + _one_image_tokens(processor, 56, 28)
    )
