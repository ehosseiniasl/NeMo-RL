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

"""Encode an image and text sample with the published Nemotron 4 V7 bundle.

The test uses the real tokenizer, template and processor config, not the
trimmed fixture in assets/n4_forge_v7. The bundle is on Lustre, so the test
skips when the bundle is absent. Set N4_V7_BUNDLE_PATH to use another copy.
"""

import os
from pathlib import Path

import pytest
import torch
from PIL import Image

pytest.importorskip("megatron.energon")

from transformers import AutoProcessor

from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_multimodal import (
    Nemotron4MultiModalProcessorAdapter,
)
from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_visual import (
    _NemotronVisualProcessorAdapter,
)
from nemo_rl.data.energon.multimodal.types import CanonicalSFTSample, MediaRef

BUNDLE = Path(
    os.environ.get(
        "N4_V7_BUNDLE_PATH",
        "/lustre/fsw/portfolios/nemotron/projects/nemotron_mfn_e2e/tokenizers/nemotron_4_v7",
    )
)
pytestmark = [
    pytest.mark.mcore,
    pytest.mark.skipif(
        not (BUNDLE / "processor_config.json").is_file(),
        reason=f"Nemotron 4 V7 bundle not found at {BUNDLE}.",
    ),
]

IMAGE_ID, IMAGE_END_ID, IMAGE_BREAK_ID = 18, 19, 20
MEDIA_IDS = {IMAGE_ID, IMAGE_END_ID, IMAGE_BREAK_ID}
PROSE = "Explain the SVG <image> element. It is not <img> or </img>."
BUDGET = {
    "min_num_patches": 1,
    "max_num_patches": 12100,
    "downsample_factor": 2,
    "video_target_num_patches": 1024,
    "video_maintain_aspect_ratio": False,
}


@pytest.fixture(scope="module")
def processor():
    return AutoProcessor.from_pretrained(BUNDLE, local_files_only=True)


def test_bundle_declares_namespaced_visual_tokens(processor) -> None:
    tokenizer = processor.tokenizer
    spellings = (
        processor.image_token,
        processor.image_end_token,
        processor.image_break_token,
    )
    assert spellings == ("<nemo:img>", "<nemo:/img>", "<nemo:img_break>")
    assert [tokenizer.convert_tokens_to_ids(s) for s in spellings] == [18, 19, 20]
    assert processor.image_token_id == IMAGE_ID
    # The V7 vocabulary keeps legacy image spellings as ordinary text.
    assert not MEDIA_IDS & set(tokenizer.encode(PROSE, add_special_tokens=False))


@pytest.mark.parametrize("omni", [False, True])
@pytest.mark.parametrize("thinking", [False, True])
def test_image_and_text_sample_uses_v7_visual_tokens(
    processor, omni: bool, thinking: bool
) -> None:
    cls = (
        Nemotron4MultiModalProcessorAdapter if omni else _NemotronVisualProcessorAdapter
    )
    adapter = cls(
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
    image = Image.new("RGB", (112, 84), (10, 40, 90))
    sample = CanonicalSFTSample(
        __key__="v7-bundle",
        __restore_key__=("v7-bundle",),
        __subflavors__={},
        __sources__=(),
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PROSE},
                    {"type": "image", "media_index": 0},
                ],
            },
            {"role": "assistant", "content": "It embeds a picture."},
        ],
        media=[MediaRef("image", image, (("width", 112), ("height", 84)))],
        tools=None,
        enable_thinking=thinking,
    )
    compact = adapter.preencode(sample)
    (plan,) = compact.visual_plans
    (width,) = plan.embedding_widths
    (row_width,) = plan.row_widths
    rows = width // row_width
    assert rows >= 2 and rows * row_width == width
    encoded = adapter.postencode(compact)
    ids = torch.cat([m["token_ids"] for m in encoded.message_log])
    mask = torch.cat([m["token_loss_mask"] for m in encoded.message_log])
    tokens = ids.tolist()

    # One image: rows of ID 18, ID 20 between rows, ID 19 once at the end.
    assert tokens.count(IMAGE_ID) == width
    assert tokens.count(IMAGE_BREAK_ID) == rows - 1
    assert tokens.count(IMAGE_END_ID) == 1
    start = tokens.index(IMAGE_ID)
    end = tokens.index(IMAGE_END_ID)
    expected = ([IMAGE_ID] * row_width + [IMAGE_BREAK_ID]) * rows
    assert tokens[start:end] == expected[:-1]
    # The HF processor lays out the same image the same way.
    hf_ids = processor(text=processor.image_token, images=[image], return_tensors="pt")[
        "input_ids"
    ][0].tolist()
    assert tokens[start : end + 1] == hf_ids
    assert not mask[torch.isin(ids, torch.tensor(sorted(MEDIA_IDS)))].any()

    # Literal "<image>", "<img>" and "</img>" in prose stay text: the counts
    # above leave no media ID for them, and the text decodes unchanged.
    assert PROSE in processor.tokenizer.decode(tokens[:start])
    target = processor.tokenizer.decode(ids[mask.bool()].tolist())
    assert target.endswith("It embeds a picture.<|im_end|>")
