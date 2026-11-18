# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Data ownership invariants for the MIMO GTP/EGTP SFT comparison."""

from functools import partial

import pytest

from nemo_rl.data.energon.topology import build_mimo_data_loader_placement
from nemo_rl.models.megatron.mimo import mimo_rank_to_lane


def topology(gtp, egtp, cp, encoder_gpus):
    language_gpus = cp * 2
    base = dict(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        expert_tensor_parallel_size=1,
    )
    return dict(
        module_parallelisms={
            "images": dict(
                base,
                context_parallel_size=1,
                expert_model_parallel_size=1,
                data_parallel_size=encoder_gpus,
                rank_offset=0,
            ),
            "language": dict(
                base,
                context_parallel_size=cp,
                expert_model_parallel_size=cp,
                data_parallel_size=2 // gtp,
                rank_offset=encoder_gpus,
                gtp_weight_remat_size=gtp,
                expert_gtp_weight_remat_size=egtp,
            ),
        }
    ), language_gpus + encoder_gpus


@pytest.mark.parametrize("cp,encoder_gpus", [(8, 4), (32, 12)])
@pytest.mark.parametrize("single_owner", [True, False])
@pytest.mark.parametrize("gtp,egtp", [(1, 1), (2, 1), (1, 2)])
def test_gtp_preserves_sample_ownership(cp, encoder_gpus, single_owner, gtp, egtp):
    baseline, world = topology(1, 1, cp, encoder_gpus)
    candidate, _ = topology(gtp, egtp, cp, encoder_gpus)
    expected = build_mimo_data_loader_placement(
        baseline, world_size=world, single_owner=single_owner
    )
    actual = build_mimo_data_loader_placement(
        candidate, world_size=world, single_owner=single_owner
    )
    assert actual.logical_world_size == 2
    assert actual.copies == expected.copies
    # Identical loader state must be portable across weight-only resharding.
    assert actual.placement_hash == expected.placement_hash
    lanes = mimo_rank_to_lane(candidate, world_size=world)
    assert lanes == mimo_rank_to_lane(baseline, world_size=world)
    assert lanes[encoder_gpus:] == [0] * cp + [1] * cp
    for lane in (0, 1):
        assert lanes[:encoder_gpus].count(lane) == encoder_gpus // 2


@pytest.mark.parametrize("single_owner", [True, False])
def test_folded_gtp_sequence_shards_route_lanes(single_owner):
    # Full fold: CP1 x GTP16 / 16 shards owns samples exactly as CP16 does.
    baseline, world = topology(1, 1, 16, 4)
    folded, _ = topology(1, 1, 16, 4)
    folded["module_parallelisms"]["language"].update(
        context_parallel_size=1,
        gtp_weight_remat_size=16,
        gtp_remat_num_sequence_shards=16,
    )
    place = partial(build_mimo_data_loader_placement, single_owner=single_owner)
    for build in (place, mimo_rank_to_lane):
        assert build(folded, world_size=world) == build(baseline, world_size=world)

    # Partial folds are rejected.
    folded["module_parallelisms"]["language"].update(
        gtp_weight_remat_size=4, gtp_remat_num_sequence_shards=2
    )
    with pytest.raises(ValueError, match="partial folds are rejected"):
        mimo_rank_to_lane(folded, world_size=world)
