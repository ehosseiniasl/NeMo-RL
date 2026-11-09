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

import pytest

pytest.importorskip("megatron.energon")

import torch
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from transformers.models.pixtral.image_processing_pixtral import PixtralImageProcessor
from transformers.models.pixtral.processing_pixtral import PixtralProcessor

from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_tokenization import (
    _processor_image_token_id,
)
from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_visual import (
    _expand_visual_placeholders,
    _NemotronVisualProcessorAdapter,
)
from nemo_rl.data.energon.multimodal.types import MediaRef


@pytest.fixture
def processor() -> PixtralProcessor:
    vocab = {"[UNK]": 0, "<img>": 1, "<img_break>": 2, "</img>": 3, "<image>": 4}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PixtralProcessor(
        image_processor=PixtralImageProcessor(
            size={"longest_edge": 448}, patch_size={"height": 14, "width": 14}
        ),
        tokenizer=PreTrainedTokenizerFast(
            tokenizer_object=tokenizer,
            unk_token="[UNK]",
            additional_special_tokens=["<img>", "<img_break>", "</img>", "<image>"],
        ),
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


@pytest.mark.parametrize("patch,merge,temporal", [(16, 2, 1), (14, 1, 1), (14, 2, 2)])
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
    assert log[0]["token_ids"].tolist() == ids.encode(
        processor.replace_image_token(expected, 0), add_special_tokens=False
    )
    assert adapter._image_break_token_id == ids.convert_tokens_to_ids("<img_break>")


def test_legacy_token_and_format_remain_unchanged(processor: PixtralProcessor) -> None:
    # A legacy NM4 export declares "<image>"; its processor resolves the id at
    # construction, which is what the shared helper reads.
    processor.image_token = "<image>"
    processor.image_token_id = 4
    adapter = _NemotronVisualProcessorAdapter(
        processor=processor,
        max_sequence_length=524288,
        patch_dim=14,
        temporal_patch_size=1,
        prompt_format="nemotron6-moe",
    )
    assert adapter._image_token_id == _processor_image_token_id(processor) == 4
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
