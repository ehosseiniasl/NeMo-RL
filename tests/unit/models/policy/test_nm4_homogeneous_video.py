# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
"""Homogeneous routing uses the existing tubelet encoder and preserves images."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

bridge = pytest.importorskip("megatron.bridge.models.nemotron4.modeling_nemotron4_vl")

from nemo_rl.models.megatron.nm4_video_temporal_compression import (
    enable_homogeneous_native_video,
)

pytestmark = pytest.mark.mcore


def test_homogeneous_video_keeps_native_embeddings_gradients_and_images(monkeypatch):
    class Patch(nn.Module):
        def __init__(self, channels):
            super().__init__()
            self.proj = nn.Linear(channels, 8, bias=False)

        def forward_patches(self, values):
            return self.proj(values)

    class Encoder(bridge.Nemotron4MIMOVisionEncoder):
        def __init__(self):
            nn.Module.__init__(self)
            self.video_temporal_patch_size = 2
            self.patch_dim = 2
            self.patch_embed = Patch(12)
            self.video_patch_embed = Patch(24)
            self.recompute_budget_gib = None
            self.padded_video_count = 0
            self.warned_frames_as_images = False

        def _forward_frames(self, values, imgs_sizes, packed_seq_params):
            return self.patch_embed.forward_patches(values)

        def _forward_embedded(self, values, imgs_sizes, packed_seq_params):
            # CPU test double for the transformer body. Tubelet grouping and
            # patch embedding above use the actual native encoder methods.
            return values

    encoder, projection = Encoder(), nn.Linear(8, 4, bias=False)
    model = SimpleNamespace(
        vision_model=encoder,
        vision_projection=projection,
        video_temporal_patch_size=2,
        vision_dp_over_cp=False,
        patch_dim=2,
    )
    values = torch.arange(240, dtype=torch.float32).reshape(1, 20, 12) / 240
    sizes = torch.tensor([[4, 4]] * 5, dtype=torch.int32)
    counts = torch.tensor([2, 1, 2], dtype=torch.int32)
    original = bridge.Nemotron4VLModel._encode_images
    monkeypatch.setattr(bridge.Nemotron4VLModel, "_encode_images", original)
    images = torch.ones(5, dtype=torch.int32)
    baseline = original(model, values, sizes, None, num_frames=images)
    enable_homogeneous_native_video()
    installed = bridge.Nemotron4VLModel._encode_images
    enable_homogeneous_native_video()
    assert bridge.Nemotron4VLModel._encode_images is installed

    actual = installed(model, values, sizes, None, num_frames=counts)
    expected = projection(
        encoder(values, imgs_sizes=sizes, packed_seq_params=None, num_frames=counts)
        .squeeze(0)
        .unsqueeze(1)
    ).squeeze(1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.shape == (12, 4)
    actual.square().sum().backward()
    for parameter in (
        encoder.video_patch_embed.proj.weight,
        encoder.patch_embed.proj.weight,
        projection.weight,
    ):
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0
    torch.testing.assert_close(
        installed(model, values, sizes, None, num_frames=images),
        baseline,
        rtol=0,
        atol=0,
    )
    model.vision_dp_over_cp = True
    with pytest.raises(NotImplementedError, match="vision_dp_over_cp=False"):
        installed(model, values, sizes, None, num_frames=counts)
