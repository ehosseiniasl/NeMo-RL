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

"""Bridge shapes retain image/video row counts through the language wire view."""

from types import SimpleNamespace

import pytest
import torch

from nemo_rl.data.energon.mimo_batch import mimo_data_plane_batch
from nemo_rl.data.multimodal_utils import (
    IMAGE_TOKEN_PLACEMENT_KEY,
    MIMO_MEDIA_OUTPUT_COUNTS_KEY,
    PackedTensor,
    mimo_bridge_shapes,
)


@pytest.mark.parametrize("rows", [[3, 5], [4, 4, 4], [0]])
def test_single_encoder_shapes_use_output_rows(rows):
    # Counts are embedding rows, including post-shuffle/video-tubelet sizing.
    data = {
        "input_ids": torch.ones((1, 16), dtype=torch.long),
        "pixel_values": PackedTensor([torch.ones((2, 3, 4, 4))], dim_to_pack=0),
        MIMO_MEDIA_OUTPUT_COUNTS_KEY: PackedTensor(
            [torch.tensor(rows, dtype=torch.int32)], dim_to_pack=0
        ),
    }
    language = mimo_data_plane_batch(data, role="language")
    assert "pixel_values" not in language
    wire, shapes = language[MIMO_MEDIA_OUTPUT_COUNTS_KEY].to_wire()
    restored = PackedTensor.from_wire(wire, shapes)
    batch = SimpleNamespace(data_dict={MIMO_MEDIA_OUTPUT_COUNTS_KEY: restored})
    assert mimo_bridge_shapes(batch, num_encoder_ranks=1, hidden_size=8) == (
        sum(rows),
        8,
    )


@pytest.mark.parametrize("empty_counts", [False, True])
def test_all_text_batch_keeps_explicit_zero_counts_on_wire(empty_counts):
    data = {"input_ids": torch.ones((2, 4), dtype=torch.long)}
    if empty_counts:
        data[MIMO_MEDIA_OUTPUT_COUNTS_KEY] = PackedTensor([None, None], dim_to_pack=0)
        data["pixel_values"] = PackedTensor([None, None], dim_to_pack=0)
    language = mimo_data_plane_batch(data, role="language")
    wire, shapes = language[MIMO_MEDIA_OUTPUT_COUNTS_KEY].to_wire()
    assert wire is not None
    restored = PackedTensor.from_wire(wire, shapes)
    for row in range(2):
        batch = SimpleNamespace(
            data_dict={MIMO_MEDIA_OUTPUT_COUNTS_KEY: restored.slice([row])}
        )
        assert mimo_bridge_shapes(batch, num_encoder_ranks=1, hidden_size=8) == (0, 8)


def test_text_row_in_mixed_batch_keeps_zero_shape_after_wire():
    counts = PackedTensor([torch.tensor([2, 3]), None], dim_to_pack=0)
    wire, shapes = counts.to_wire()
    restored = PackedTensor.from_wire(wire, shapes)
    batch = SimpleNamespace(
        data_dict={MIMO_MEDIA_OUTPUT_COUNTS_KEY: restored.slice([1])}
    )
    assert mimo_bridge_shapes(batch, num_encoder_ranks=1, hidden_size=8) == (0, 8)


def test_missing_image_counts_are_not_treated_as_text_only():
    data = {
        "input_ids": torch.ones((1, 4), dtype=torch.long),
        "pixel_values": PackedTensor([torch.ones((1, 3, 4, 4))], dim_to_pack=0),
    }
    language = mimo_data_plane_batch(data, role="language")
    assert MIMO_MEDIA_OUTPUT_COUNTS_KEY not in language
    with pytest.raises(ValueError, match="media output counts"):
        mimo_bridge_shapes(
            SimpleNamespace(data_dict=language), num_encoder_ranks=1, hidden_size=8
        )


def test_single_encoder_rejects_non_host_counts():
    batch = SimpleNamespace(
        data_dict={
            MIMO_MEDIA_OUTPUT_COUNTS_KEY: PackedTensor(
                [torch.ones(1, device="meta", dtype=torch.int32)], dim_to_pack=0
            )
        }
    )
    with pytest.raises(ValueError, match="stay on the host"):
        mimo_bridge_shapes(batch, num_encoder_ranks=1, hidden_size=8)


@pytest.mark.parametrize(
    ("placement", "expected"),
    [
        ([[2, 3, 0], [0, 2, 1], [5, 4, 1]], [(3, 8), (6, 8), (0, 8)]),
        ([[0, 0, 0]], [(0, 8), (0, 8), (0, 8)]),
    ],
)
def test_fan_in_still_uses_ownership_not_local_counts(placement, expected):
    batch = SimpleNamespace(
        data_dict={
            IMAGE_TOKEN_PLACEMENT_KEY: PackedTensor(
                [torch.tensor(placement)], dim_to_pack=0
            ),
            MIMO_MEDIA_OUTPUT_COUNTS_KEY: PackedTensor(
                [torch.tensor([3])], dim_to_pack=0
            ),
        }
    )
    assert mimo_bridge_shapes(batch, num_encoder_ranks=3, hidden_size=8) == expected
