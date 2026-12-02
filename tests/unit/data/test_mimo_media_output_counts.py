# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

import pytest
import torch

from nemo_rl.data.energon.mimo_image_split import (
    EncoderMediaSplit,
    EncoderShard,
    apply_encoder_media_split,
    attach_mimo_media_output_counts,
    encoder_shard_for_rank,
    select_encoder_shard_media,
)
from nemo_rl.data.multimodal_utils import (
    MIMO_MEDIA_OUTPUT_COUNTS_KEY,
    PackedTensor,
    mimo_media_output_counts,
    radio_token_count,
)

# NT4 Nano's vision_config: patch_size 14, and a 1036x1036 processed image, for
# which the Nemotron4 processor emits 1369 image placeholders.
NT4_PATCH_DIM = 14


def test_matches_observed_placeholder_count():
    assert radio_token_count(height=1036, width=1036, patch_dim=NT4_PATCH_DIM) == 1369


def test_counts_are_per_image_and_order_follows_rows():
    # 1008 is 72 patches wide, which the 2x2 shuffle can halve; 518 would be 37
    # and is rejected, so a non-square case has to keep both grid dims even.
    sizes = torch.tensor([[1036, 1036], [1036, 1008]], dtype=torch.int32)
    counts = mimo_media_output_counts(sizes, patch_dim=NT4_PATCH_DIM)
    assert counts.tolist() == [1369, 74 * 72 // 4]
    assert counts.dtype == torch.int32


def test_flat_image_sizes_are_reshaped():
    flat = torch.tensor([1036, 1036], dtype=torch.int32)
    assert mimo_media_output_counts(flat, patch_dim=NT4_PATCH_DIM).tolist() == [1369]


def test_rejects_sizes_that_are_not_whole_patches():
    # 1036 is divisible by 14 but not by 16, which is why the count cannot be
    # derived without the model's own patch size.
    with pytest.raises(ValueError, match="not divisible by patch_dim"):
        radio_token_count(height=1036, width=1036, patch_dim=16)


def test_rejects_patch_grids_the_pixel_shuffle_cannot_halve():
    with pytest.raises(ValueError, match="2x2 RADIO pixel shuffle"):
        radio_token_count(height=14, width=14, patch_dim=NT4_PATCH_DIM)


def test_rejects_nonpositive_patch_dim():
    with pytest.raises(ValueError, match="greater than zero"):
        radio_token_count(height=1036, width=1036, patch_dim=0)


def _rollout_media_batch(sizes_per_pack):
    """Mimic the media fields rollout_reassembler builds: one row per pack."""
    return {
        "pixel_values": PackedTensor(
            [torch.zeros((sum(len(s) for s in sizes_per_pack), 3))], dim_to_pack=0
        ),
        "imgs_sizes": PackedTensor(
            [torch.tensor(sizes, dtype=torch.int32) for sizes in sizes_per_pack],
            dim_to_pack=0,
        ),
    }


def test_attaches_counts_to_a_rollout_batch():
    batch = _rollout_media_batch([[[1036, 1036], [1036, 1008]]])
    attach_mimo_media_output_counts(batch, patch_dim=NT4_PATCH_DIM)
    counts = batch[MIMO_MEDIA_OUTPUT_COUNTS_KEY]
    assert counts.tensors[0].tolist() == [1369, 74 * 72 // 4]


def test_attach_is_a_no_op_without_pixels():
    batch = {"imgs_sizes": PackedTensor([torch.tensor([[1036, 1036]])], dim_to_pack=0)}
    attach_mimo_media_output_counts(batch, patch_dim=NT4_PATCH_DIM)
    assert MIMO_MEDIA_OUTPUT_COUNTS_KEY not in batch


def test_attach_requires_imgs_sizes_when_pixels_are_present():
    batch = {"pixel_values": PackedTensor([torch.zeros((1, 3))], dim_to_pack=0)}
    with pytest.raises(ValueError, match="require 'imgs_sizes'"):
        attach_mimo_media_output_counts(batch, patch_dim=NT4_PATCH_DIM)


def test_attach_rejects_counts_that_disagree_with_geometry():
    batch = _rollout_media_batch([[[1036, 1036]]])
    batch[MIMO_MEDIA_OUTPUT_COUNTS_KEY] = PackedTensor(
        [torch.tensor([1234], dtype=torch.int32)], dim_to_pack=0
    )
    with pytest.raises(ValueError, match="disagree with the counts"):
        attach_mimo_media_output_counts(batch, patch_dim=NT4_PATCH_DIM)


def test_attach_accepts_counts_the_task_encoder_already_set():
    batch = _rollout_media_batch([[[1036, 1036]]])
    batch[MIMO_MEDIA_OUTPUT_COUNTS_KEY] = PackedTensor(
        [torch.tensor([1369], dtype=torch.int32)], dim_to_pack=0
    )
    attach_mimo_media_output_counts(batch, patch_dim=NT4_PATCH_DIM)
    assert batch[MIMO_MEDIA_OUTPUT_COUNTS_KEY].tensors[0].tolist() == [1369]


# One 1036x1036 image is a 74x74 patch grid, so 5476 patches and 1369 outputs.
PATCHES_PER_IMAGE = 74 * 74
OUTPUTS_PER_IMAGE = PATCHES_PER_IMAGE // 4


def _two_image_rollout_batch(*, patchified: bool):
    """Build the media of one pack holding two equal images.

    Energon rows keep a leading segment axis; rollout rows drop it. Both carry
    the same patches in the same order.
    """
    pixels = torch.arange(2 * PATCHES_PER_IMAGE * 4, dtype=torch.float32).reshape(
        2 * PATCHES_PER_IMAGE, 4
    )
    if patchified:
        pixels = pixels.unsqueeze(0)
    return {
        "pixel_values": PackedTensor([pixels], dim_to_pack=0),
        "imgs_sizes": PackedTensor(
            [torch.tensor([[1036, 1036], [1036, 1036]], dtype=torch.int32)],
            dim_to_pack=0,
        ),
        "num_frames": PackedTensor(
            [torch.tensor([1, 1], dtype=torch.int32)], dim_to_pack=0
        ),
    }


@pytest.mark.parametrize("patchified", [False, True])
def test_split_halves_two_images_in_either_pixel_layout(patchified):
    kept = []
    for index in range(2):
        batch = _two_image_rollout_batch(patchified=patchified)
        apply_encoder_media_split(
            batch,
            EncoderMediaSplit(
                shard=EncoderShard(index=index, count=2),
                patch_dim=NT4_PATCH_DIM,
                temporal_patch_size=2,
                frame_weight=165,
            ),
            row_groups=[(0, 1)],
        )
        pixels = batch["pixel_values"].tensors[0]
        assert pixels.ndim == (3 if patchified else 2)
        assert pixels.shape[-2] == PATCHES_PER_IMAGE
        assert batch[MIMO_MEDIA_OUTPUT_COUNTS_KEY].tensors[0].tolist() == [
            OUTPUTS_PER_IMAGE
        ]
        kept.append(pixels.reshape(-1, 4))

    whole = _two_image_rollout_batch(patchified=patchified)["pixel_values"].tensors[0]
    assert torch.equal(torch.cat(kept, dim=0), whole.reshape(-1, 4))


def test_split_rejects_pixels_that_disagree_with_imgs_sizes():
    batch = _two_image_rollout_batch(patchified=False)
    batch["pixel_values"] = PackedTensor(
        [torch.zeros((PATCHES_PER_IMAGE, 4))], dim_to_pack=0
    )
    with pytest.raises(ValueError, match="disagree with imgs_sizes"):
        apply_encoder_media_split(
            batch,
            EncoderMediaSplit(
                shard=EncoderShard(index=0, count=2),
                patch_dim=NT4_PATCH_DIM,
                temporal_patch_size=2,
                frame_weight=165,
            ),
            row_groups=[(0, 1)],
        )


# A 28x28 image is a 2x2 patch grid: 4 patches and 1 output.
SMALL_PATCHES = 4


def _rollout_rows(images_per_row):
    """Build one rollout row per sample, each with its own 28x28 images."""
    pixels, sizes, frames = [], [], []
    first = 0
    for images in images_per_row:
        patches = images * SMALL_PATCHES
        pixels.append(
            torch.arange(first, first + patches * 4, dtype=torch.float32).reshape(
                patches, 4
            )
        )
        first += patches * 4
        sizes.append(torch.tensor([[28, 28]] * images, dtype=torch.int32))
        frames.append(torch.ones(images, dtype=torch.int32))
    return {
        "pixel_values": PackedTensor(pixels, dim_to_pack=0),
        "imgs_sizes": PackedTensor(sizes, dim_to_pack=0),
        "num_frames": PackedTensor(frames, dim_to_pack=0),
    }


def _split(batch, *, index, count, row_groups):
    apply_encoder_media_split(
        batch,
        EncoderMediaSplit(
            shard=EncoderShard(index=index, count=count),
            patch_dim=NT4_PATCH_DIM,
            temporal_patch_size=2,
            frame_weight=165,
        ),
        row_groups=row_groups,
    )
    return batch


def _joined(field, rows):
    return torch.cat([t for t in field.tensors[:rows] if t is not None], dim=0)


@pytest.mark.parametrize("count", [2, 3, 4])
def test_split_of_a_multi_sample_microbatch_joins_in_token_order(count):
    # Sample 0 holds three images and sample 1 one, so a cut falls inside
    # sample 0. The Bridge fan-in joins each shard's outputs in shard order,
    # which must reproduce the microbatch's media in token (row) order.
    images_per_row = [3, 1]
    whole = _rollout_rows(images_per_row)
    shards = [
        _split(_rollout_rows(images_per_row), index=i, count=count, row_groups=[(0, 2)])
        for i in range(count)
    ]

    joined_pixels = torch.cat(
        [
            _joined(shard["pixel_values"], 2)
            for shard in shards
            if any(t is not None for t in shard["pixel_values"].tensors)
        ],
        dim=0,
    )
    assert torch.equal(joined_pixels, _joined(whole["pixel_values"], 2))
    joined_counts = torch.cat(
        [
            _joined(shard[MIMO_MEDIA_OUTPUT_COUNTS_KEY], 2)
            for shard in shards
            if any(t is not None for t in shard[MIMO_MEDIA_OUTPUT_COUNTS_KEY].tensors)
        ]
    )
    assert joined_counts.tolist() == [1] * sum(images_per_row)


def test_split_keeps_microbatches_apart():
    # Two microbatches of one sample each: every microbatch is cut on its own,
    # so each shard holds media of both.
    images_per_row = [2, 2]
    first, second = (
        _split(
            _rollout_rows(images_per_row), index=i, count=2, row_groups=[(0, 1), (1, 2)]
        )
        for i in range(2)
    )
    whole = _rollout_rows(images_per_row)["pixel_values"].tensors
    for row in range(2):
        joined = torch.cat(
            [first["pixel_values"].tensors[row], second["pixel_values"].tensors[row]]
        )
        assert torch.equal(joined, whole[row])


@pytest.mark.parametrize("row_groups", [[(0, 1)], [(1, 2)], [(0, 1), (2, 2)]])
def test_split_rejects_row_groups_that_do_not_tile_the_batch(row_groups):
    with pytest.raises(ValueError, match="Row groups must tile"):
        _split(_rollout_rows([1, 1]), index=0, count=2, row_groups=row_groups)


def test_encoder_shard_for_rank_lays_ranks_out_in_lanes():
    assigned = [
        encoder_shard_for_rank(dp_rank=rank, dp_size=8, language_dp_size=4)
        for rank in range(8)
    ]
    assert [(shard.index, lane) for shard, lane in assigned] == [
        (0, 0),
        (1, 0),
        (0, 1),
        (1, 1),
        (0, 2),
        (1, 2),
        (0, 3),
        (1, 3),
    ]
    assert all(shard.count == 2 for shard, _ in assigned)


def test_encoder_shard_for_rank_requires_a_whole_multiple():
    with pytest.raises(ValueError, match="multiple of"):
        encoder_shard_for_rank(dp_rank=0, dp_size=6, language_dp_size=4)


@pytest.mark.parametrize("patchified", [False, True])
@pytest.mark.parametrize("generations", [1, 16])
def test_single_shard_preserves_shared_rollout_media(patchified, generations):
    one = _two_image_rollout_batch(patchified=patchified)
    attach_mimo_media_output_counts(one, patch_dim=NT4_PATCH_DIM)
    batch = {
        key: PackedTensor.concat([value.enable_deduplication()] * generations)
        for key, value in one.items()
    }
    batch["input_ids"] = torch.full((generations, 2 * OUTPUTS_PER_IMAGE), 99)
    selected = select_encoder_shard_media(
        batch,
        shard=EncoderShard(index=0, count=1),
        patch_dim=NT4_PATCH_DIM,
        temporal_patch_size=2,
        frame_weight=165,
        image_token_id=99,
        row_groups=[(0, generations)],
    )
    for key in one:
        # Identity preserves physical storage and provenance, not only values.
        assert selected[key] is batch[key]
        assert selected[key].deduplication_enabled
        for row in range(generations):
            torch.testing.assert_close(
                selected[key].slice([row]).as_tensor(), one[key].as_tensor()
            )


def test_single_shard_still_checks_image_placeholders():
    batch = _two_image_rollout_batch(patchified=False)
    attach_mimo_media_output_counts(batch, patch_dim=NT4_PATCH_DIM)
    batch["input_ids"] = torch.full((1, 2 * OUTPUTS_PER_IMAGE - 1), 99)
    with pytest.raises(ValueError, match="placeholders"):
        select_encoder_shard_media(
            batch,
            shard=EncoderShard(index=0, count=1),
            patch_dim=NT4_PATCH_DIM,
            temporal_patch_size=2,
            frame_weight=165,
            image_token_id=99,
        )


def test_single_shard_keeps_media_objects_after_a_wire_round_trip():
    # GRPO workers receive media through TQ, which expands shared rows.
    batch = {}
    for key, value in _two_image_rollout_batch(patchified=False).items():
        shared = PackedTensor.concat([value.enable_deduplication()] * 16)
        nested, shapes = shared.to_wire()
        batch[key] = PackedTensor.from_wire(
            nested,
            shapes,
            preprocess_mode=shared.preprocess_mode,
            preprocess_kwargs=shared.preprocess_kwargs,
        )
    received = dict(batch)
    batch["input_ids"] = torch.full((16, 2 * OUTPUTS_PER_IMAGE), 99)
    apply_encoder_media_split(
        batch,
        EncoderMediaSplit(
            shard=EncoderShard(index=0, count=1),
            patch_dim=NT4_PATCH_DIM,
            temporal_patch_size=2,
            frame_weight=165,
            image_token_id=99,
        ),
        row_groups=[(0, 16)],
    )
    for key, value in received.items():
        assert batch[key] is value


def _video_rollout_batch(sizes_per_pack, frames_per_pack):
    batch = _rollout_media_batch(sizes_per_pack)
    batch["num_frames"] = PackedTensor(
        [torch.tensor(frames, dtype=torch.int32) for frames in frames_per_pack],
        dim_to_pack=0,
    )
    return batch


def test_attach_mimo_media_output_counts_video_tubelets_t1_and_t2():
    # Four 560x560 frames (40x40 patches -> 400 RADIO tokens per frame/tubelet).
    sizes = [[560, 560]] * 4
    batch_t1 = _video_rollout_batch([sizes], [[4]])
    attach_mimo_media_output_counts(
        batch_t1, patch_dim=NT4_PATCH_DIM, temporal_patch_size=1
    )
    t1 = batch_t1[MIMO_MEDIA_OUTPUT_COUNTS_KEY].tensors[0]

    batch_t2 = _video_rollout_batch([sizes], [[4]])
    attach_mimo_media_output_counts(
        batch_t2, patch_dim=NT4_PATCH_DIM, temporal_patch_size=2
    )
    t2 = batch_t2[MIMO_MEDIA_OUTPUT_COUNTS_KEY].tensors[0]

    assert t1.tolist() == [400, 400, 400, 400]
    assert t2.tolist() == [400, 400]
    assert t1.dtype == torch.int32 and t2.dtype == torch.int32

    # Mixed image (1 frame) + video (4 frames) pack under T=2 -> 1 + 2 = 3 units.
    mixed_sizes = [[1036, 1036], [560, 560], [560, 560], [560, 560], [560, 560]]
    mixed_batch = _video_rollout_batch([mixed_sizes], [[1, 4]])
    attach_mimo_media_output_counts(
        mixed_batch, patch_dim=NT4_PATCH_DIM, temporal_patch_size=2
    )
    assert mixed_batch[MIMO_MEDIA_OUTPUT_COUNTS_KEY].tensors[0].tolist() == [
        1369,
        400,
        400,
    ]


@pytest.mark.parametrize(
    ("sizes", "num_frames", "temporal_patch_size", "match"),
    [
        ([[560, 560]] * 3, [3], 2, "not divisible by temporal_patch_size=2"),
        ([[560, 560]] * 4, [2], 2, "must describe every frame"),
        ([[560, 560]] * 2, [0, 2], 2, "must be positive"),
        ([[560, 560]] * 2, [2], 0, "temporal_patch_size must be positive"),
        ([[14, 14]] * 2, [2], 2, "2x2 RADIO pixel shuffle"),
    ],
)
def test_attach_mimo_media_output_counts_video_rejects_invalid_geometry(
    sizes, num_frames, temporal_patch_size, match
):
    batch = _video_rollout_batch([sizes], [num_frames])
    with pytest.raises(ValueError, match=match):
        attach_mimo_media_output_counts(
            batch,
            patch_dim=NT4_PATCH_DIM,
            temporal_patch_size=temporal_patch_size,
        )


def test_attach_mimo_media_output_counts_rejects_non_matching_num_frames():
    bad_type = _rollout_media_batch([[[560, 560]] * 2])
    bad_type["num_frames"] = torch.tensor([2], dtype=torch.int32)
    with pytest.raises(ValueError, match="matching 'num_frames'"):
        attach_mimo_media_output_counts(
            bad_type, patch_dim=NT4_PATCH_DIM, temporal_patch_size=2
        )

    bad_len = _rollout_media_batch([[[560, 560]] * 2, [[560, 560]] * 2])
    bad_len["num_frames"] = PackedTensor(
        [torch.tensor([2], dtype=torch.int32)], dim_to_pack=0
    )
    with pytest.raises(ValueError, match="matching 'num_frames'"):
        attach_mimo_media_output_counts(
            bad_len, patch_dim=NT4_PATCH_DIM, temporal_patch_size=2
        )


@pytest.mark.parametrize("temporal_patch_size", [1, 2])
@pytest.mark.parametrize("shard_count", [1, 2])
def test_apply_encoder_media_split_video_rollout_t1_and_t2(
    temporal_patch_size: int, shard_count: int
):
    # One 8-frame 560x560 video -> 8 units for T=1 (3200 placeholders) or
    # 4 tubelet units for T=2 (1600 placeholders).
    num_frames = 8
    patches_per_frame = (560 // NT4_PATCH_DIM) ** 2
    outputs_per_unit = patches_per_frame // 4
    num_units = num_frames // temporal_patch_size
    full_pixels = torch.arange(
        num_frames * patches_per_frame * 4, dtype=torch.float32
    ).reshape(num_frames * patches_per_frame, 4)
    input_ids = torch.full((1, num_units * outputs_per_unit), 99, dtype=torch.long)

    kept_pixels = []
    kept_counts = []
    kept_frames = []
    for index in range(shard_count):
        batch = {
            "pixel_values": PackedTensor([full_pixels.clone()], dim_to_pack=0),
            "imgs_sizes": PackedTensor(
                [torch.tensor([[560, 560]] * num_frames, dtype=torch.int32)],
                dim_to_pack=0,
            ),
            "num_frames": PackedTensor(
                [torch.tensor([num_frames], dtype=torch.int32)], dim_to_pack=0
            ),
            "input_ids": input_ids,
        }
        apply_encoder_media_split(
            batch,
            EncoderMediaSplit(
                shard=EncoderShard(index=index, count=shard_count),
                patch_dim=NT4_PATCH_DIM,
                temporal_patch_size=temporal_patch_size,
                frame_weight=165,
                image_token_id=99,
            ),
            row_groups=[(0, 1)],
        )
        kept_pixels.append(batch["pixel_values"].as_tensor())
        kept_counts.append(batch[MIMO_MEDIA_OUTPUT_COUNTS_KEY].as_tensor())
        kept_frames.append(batch["num_frames"].as_tensor())

    assert torch.equal(torch.cat(kept_pixels, dim=0), full_pixels)
    assert torch.cat(kept_counts, dim=0).tolist() == [outputs_per_unit] * num_units
    assert sum(int(t.sum()) for t in kept_frames) == num_frames
    if shard_count == 2:
        for shard_frames in kept_frames:
            assert int(shard_frames.sum()) % temporal_patch_size == 0
