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

import numpy as np
import pytest
import torch
from PIL import Image

from nemo_rl.environments.nemotron_utils import (
    NEMOTRON_NATIVE_VLLM_VIDEO_PROCESSOR_NAMES,
    NEMOTRON_VIDEO_PROCESSOR_NAMES,
    _resize_and_normalize_nemotron_video_frame,
    get_image_placeholder_token_ids,
    supports_image_placeholder_run_parity,
)


@pytest.mark.vllm
def test_policy_video_resize_matches_stock_vllm() -> None:
    """Keep policy pixels numerically aligned with unmodified vLLM 0.25.1."""
    stock_processor = pytest.importorskip(
        "vllm.transformers_utils.processors.nano_nemotron_vl"
    )
    stock_resize = stock_processor._bicubic_resize_and_normalize
    stock_resize = getattr(stock_resize, "_torchdynamo_orig_callable", stock_resize)

    frame_array = np.arange(5 * 7 * 3, dtype=np.uint8).reshape(5, 7, 3)
    frame = Image.fromarray(frame_array, mode="RGB")
    norm_mean = torch.tensor([0.5, 0.4, 0.3], dtype=torch.float32).view(3, 1, 1)
    norm_std = torch.tensor([0.2, 0.3, 0.4], dtype=torch.float32).view(3, 1, 1)

    actual = _resize_and_normalize_nemotron_video_frame(
        frame,
        target_height=8,
        target_width=12,
        norm_mean=norm_mean,
        norm_std=norm_std,
    )
    expected = stock_resize(
        torch.from_numpy(np.expand_dims(frame_array, axis=0)),
        size=(8, 12),
        norm_mean=norm_mean.unsqueeze(0),
        norm_std=norm_std.unsqueeze(0),
        dtype=torch.float32,
    ).squeeze(0)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "processor_name",
    [
        "NemotronH_Omni_Reasoning_V3Processor",
        "NemotronH_Super_Omni_Reasoning_V3Processor",
    ],
)
def test_omni_processor_aliases_are_nemotron_video_processors(processor_name):
    assert processor_name in NEMOTRON_VIDEO_PROCESSOR_NAMES
    assert processor_name in NEMOTRON_NATIVE_VLLM_VIDEO_PROCESSOR_NAMES


def test_nemotron4_processor_is_registered_for_native_vllm_video_only() -> None:
    assert "Nemotron4Processor" in NEMOTRON_NATIVE_VLLM_VIDEO_PROCESSOR_NAMES
    assert "Nemotron4Processor" not in NEMOTRON_VIDEO_PROCESSOR_NAMES
    assert NEMOTRON_VIDEO_PROCESSOR_NAMES <= NEMOTRON_NATIVE_VLLM_VIDEO_PROCESSOR_NAMES


class _Tokenizer:
    def __init__(self, vocab: dict[str, int]) -> None:
        self.vocab = vocab
        self.unk_token_id = 0

    def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]:
        return [self.vocab.get(token, 0) for token in tokens]


def _processor(name: str, **attrs):
    return type(name, (), attrs)()


def test_placeholder_ids_for_start_delimited_processor() -> None:
    processor = _processor(
        "NemotronH_Omni_Reasoning_V3Processor",
        tokenizer=_Tokenizer({"<image>": 5, "<img>": 6, "</img>": 7}),
    )
    assert get_image_placeholder_token_ids(processor) == (5, 6, 7)
    assert supports_image_placeholder_run_parity(processor)


def test_no_run_parity_when_image_token_is_the_start_token() -> None:
    """nemotron4 SSA exports use "<img>" as the per-patch token, with no start token."""
    processor = _processor(
        "Nemotron4Processor",
        image_token="<img>",
        image_start_token="<img>",
        tokenizer=_Tokenizer({"<img>": 10, "</img>": 11}),
    )
    assert get_image_placeholder_token_ids(processor) is None
    assert not supports_image_placeholder_run_parity(processor)


def test_no_run_parity_for_namespaced_nemotron4_processor() -> None:
    """Newer exports use <nemo:img>/<nemo:/img>/<nemo:img_break> and have no "<img>"."""
    processor = _processor(
        "Nemotron4Processor",
        image_token="<nemo:img>",
        image_end_token="<nemo:/img>",
        image_break_token="<nemo:img_break>",
        tokenizer=_Tokenizer(
            {"<nemo:img>": 10, "<nemo:/img>": 11, "<nemo:img_break>": 12}
        ),
    )
    assert get_image_placeholder_token_ids(processor) is None
    assert not supports_image_placeholder_run_parity(processor)
