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

from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from transformers import AutoProcessor, PixtralImageProcessor

from nemo_rl.data.captured_media import pack_images
from nemo_rl.data.llm_message_utils import batched_message_log_to_flat_message
from nemo_rl.data.multimodal_utils import (
    PackedTensor,
    _materialize_ragged_pixel_values,
    _patchify_segments,
    extract_multimodal_model_inputs,
)
from nemo_rl.distributed.batched_data_dict import BatchedDataDict


class PixtralProcessor:
    tokenizer = SimpleNamespace(model_input_names=["input_ids", "attention_mask"])
    image_processor = SimpleNamespace(
        model_input_names=["pixel_values", "image_sizes"], patch_size=16
    )
    model_input_names = ["input_ids", "pixel_values", "image_sizes"]


@pytest.mark.parametrize("alias", ["image_sizes", "imgs_sizes", "both", "neither"])
def test_stacked_images_emit_only_canonical_sizes(alias: str) -> None:
    sizes = torch.tensor([[16, 32], [16, 32]])
    processed = {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "pixel_values": torch.zeros(2, 3, 16, 32),
    }
    if alias in {"image_sizes", "both"}:
        processed["image_sizes"] = sizes
    if alias in {"imgs_sizes", "both"}:
        processed["imgs_sizes"] = sizes.to(torch.int32)
    inputs = extract_multimodal_model_inputs(PixtralProcessor(), processed)
    assert "image_sizes" not in inputs
    torch.testing.assert_close(inputs["imgs_sizes"].as_tensor(), sizes.to(torch.int32))
    torch.testing.assert_close(
        inputs["num_frames"].as_tensor(), torch.ones(2, dtype=torch.int32)
    )
    assert ("image_sizes" in processed) == (alias in {"image_sizes", "both"})


def test_ragged_images_preserve_processor_sizes_before_patchification() -> None:
    processed = {
        "input_ids": [[1, 2, 3]],
        "pixel_values": [torch.zeros(3, 16, 32), torch.zeros(3, 32, 16)],
        "image_sizes": [[16, 32], [32, 16]],
    }
    materialized = _materialize_ragged_pixel_values(processed, PixtralProcessor())
    inputs = extract_multimodal_model_inputs(PixtralProcessor(), materialized)
    assert "image_sizes" not in materialized and "image_sizes" not in inputs
    torch.testing.assert_close(
        inputs["imgs_sizes"].as_tensor(),
        torch.tensor([[16, 32], [32, 16]], dtype=torch.int32),
    )
    assert BatchedDataDict(inputs).get_multimodal_dict(as_tensors=True)[
        "pixel_values"
    ].shape == (1, 4, 768)


def test_conflicting_size_aliases_are_rejected() -> None:
    processed = {
        "input_ids": torch.tensor([[1]]),
        "pixel_values": torch.zeros(1, 3, 16, 32),
        "image_sizes": torch.tensor([[16, 32]]),
        "imgs_sizes": torch.tensor([[32, 16]]),
    }
    with pytest.raises(ValueError, match="image_sizes and imgs_sizes disagree"):
        extract_multimodal_model_inputs(PixtralProcessor(), processed)


def test_other_processors_keep_their_image_sizes_field() -> None:
    processor = SimpleNamespace(
        tokenizer=PixtralProcessor.tokenizer,
        image_processor=PixtralProcessor.image_processor,
        model_input_names=PixtralProcessor.model_input_names,
    )
    processed = {
        "input_ids": torch.tensor([[1]]),
        "pixel_values": torch.zeros(1, 3, 16, 32),
        "image_sizes": torch.tensor([[16, 32]]),
    }
    inputs = extract_multimodal_model_inputs(processor, processed)
    assert "image_sizes" in inputs and "imgs_sizes" not in inputs


@pytest.mark.parametrize("as_segments", [False, True])
@pytest.mark.parametrize("patch_dim", [14, 16])
def test_padded_frames_crop_to_sizes_before_mimo_patchification(as_segments, patch_dim):
    from nemo_rl.data.captured_media import pack_images

    height, width = 4 * patch_dim, 3 * patch_dim
    pixels = torch.arange(2 * 3 * height * width, dtype=torch.float32).reshape(
        2, 3, height, width
    )
    sizes = torch.tensor(
        [[2 * patch_dim, width], [height, patch_dim]], dtype=torch.int32
    )
    processor = PixtralProcessor()
    processor.image_processor = SimpleNamespace(
        model_input_names=["pixel_values", "image_sizes"], patch_size=patch_dim
    )
    processed = {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "pixel_values": [pixels[:1], pixels[1:]] if as_segments else pixels,
        "imgs_sizes": sizes,
    }
    inputs = extract_multimodal_model_inputs(processor, processed)
    actual = BatchedDataDict(inputs).get_multimodal_dict(as_tensors=True)[
        "pixel_values"
    ]
    expected = pack_images(pixels, sizes, patch_size=patch_dim)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.shape[1] == int(torch.prod(sizes // patch_dim, dim=1).sum())
    # Extraction must not mutate the caller's padded frames.
    assert processed["pixel_values"][0].shape[-2:] == (height, width)
    # Exercise the same MIMO assertion that stopped production.
    from nemo_rl.data.energon.mimo_image_split import (
        EncoderShard,
        select_encoder_shard_media,
    )
    from nemo_rl.data.multimodal_utils import PackedTensor

    packed = {
        key: PackedTensor.merge_segments([value.enable_deduplication()])
        for key, value in inputs.items()
    }
    shards = [
        select_encoder_shard_media(
            packed,
            shard=EncoderShard(index=i, count=2),
            patch_dim=patch_dim,
            temporal_patch_size=1,
            frame_weight=0,
        )
        for i in range(2)
    ]
    joined = torch.cat([shard["pixel_values"].as_tensor() for shard in shards], dim=1)
    torch.testing.assert_close(joined, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "sizes",
    [
        [[0, 32], [32, 16]],
        [[32, 32], [32, 16]],
    ],
)
def test_each_raw_frame_validates_its_own_size(sizes):
    processed = {
        "input_ids": torch.tensor([[1]]),
        "pixel_values": [torch.zeros(1, 3, 16, 32), torch.zeros(1, 3, 32, 16)],
        "imgs_sizes": torch.tensor(sizes),
    }
    with pytest.raises(ValueError, match="imgs_sizes must fit"):
        inputs = extract_multimodal_model_inputs(PixtralProcessor(), processed)
        BatchedDataDict(inputs).get_multimodal_dict(as_tensors=True)


def test_extraction_keeps_one_raw_segment_for_transport():
    import ray.cloudpickle as pickle

    pixels = torch.zeros(32, 3, 64, 48)
    sizes = torch.tensor([[64, 48]] * 32)
    sizes[0] = torch.tensor([32, 48])
    inputs = extract_multimodal_model_inputs(
        PixtralProcessor(),
        {"input_ids": torch.tensor([[1]]), "pixel_values": pixels, "imgs_sizes": sizes},
    )
    packed = inputs["pixel_values"]
    # Views of one frame can otherwise each pickle the entire video storage.
    serialized = pickle.dumps(packed)
    assert len(serialized) < 2 * pixels.numel() * pixels.element_size()
    restored = pickle.loads(serialized)
    torch.testing.assert_close(restored.as_tensor(), packed.as_tensor(), rtol=0, atol=0)
    assert len(packed.tensors) == 1
    patches = packed.tensors[0]
    assert patches.ndim == 4
    assert (
        patches.untyped_storage().nbytes() == patches.numel() * patches.element_size()
    )


@pytest.mark.parametrize("return_tensors", [None, "pt"])
@pytest.mark.parametrize("patch_dim", [14, 16])
def test_real_pixtral_image_processor_matches_individual_images(
    return_tensors, patch_dim
):
    processor = PixtralProcessor()
    processor.image_processor = PixtralImageProcessor(
        patch_size=patch_dim, size={"longest_edge": 8 * patch_dim}
    )
    images = [
        Image.new("RGB", (4 * patch_dim, 2 * patch_dim), (25, 70, 190)),
        Image.new("RGB", (2 * patch_dim, 4 * patch_dim), (210, 45, 10)),
    ]
    batch = dict(processor.image_processor(images, return_tensors=return_tensors))
    batch["input_ids"] = [[1, 2, 3]]
    batch = _materialize_ragged_pixel_values(batch, processor)
    actual = BatchedDataDict(
        extract_multimodal_model_inputs(processor, batch)
    ).get_multimodal_dict(as_tensors=True)["pixel_values"]
    # Processing images independently never introduces cross-image padding.
    individual = [
        processor.image_processor(image, return_tensors="pt")["pixel_values"]
        for image in images
    ]
    expected = _patchify_segments(individual, patch_dim=patch_dim)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.shape == (1, 16, 3 * patch_dim**2)


@pytest.mark.parametrize(
    "processor_name",
    [
        "NemotronNanoVLV2Processor",
        "NemotronH_Nano_Omni_Reasoning_V3Processor",
        "NemotronH_Super_Omni_Reasoning_V3Processor",
        "NemotronH_Omni_Reasoning_V3Processor",
        "Nemotron4Processor",
    ],
)
@pytest.mark.parametrize("layout", ["raw", "ragged", "prepatchified"])
def test_placeholder_processor_layout_compatibility(processor_name, layout):
    # Contract fixtures for the custom remote-code processor output formats.
    processor = type(processor_name, (PixtralProcessor,), {})()
    images = [
        torch.arange(3 * 32 * 48, dtype=torch.float32).reshape(1, 3, 32, 48),
        torch.arange(3 * 48 * 32, dtype=torch.float32).reshape(1, 3, 48, 32),
    ]
    sizes = torch.tensor([[32, 48], [48, 32]])
    expected = _patchify_segments(images, patch_dim=16)
    if layout == "raw":
        pixels = torch.full((2, 3, 48, 48), -999.0)
        pixels[0, :, :32, :48] = images[0][0]
        pixels[1, :, :48, :32] = images[1][0]
    elif layout == "ragged":
        pixels = images
    else:
        pixels = expected
    processed = {
        "input_ids": torch.tensor([[1, 2]]),
        "pixel_values": pixels,
        "imgs_sizes": sizes,
        "num_frames": torch.tensor([2]),
    }
    inputs = extract_multimodal_model_inputs(processor, processed)
    actual = BatchedDataDict(inputs).get_multimodal_dict(as_tensors=True)[
        "pixel_values"
    ]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    if layout != "prepatchified":
        padded = inputs["pixel_values"].as_tensor(mode="pad_to_max_shape")
        assert padded.shape == (2, 3, 48, 48)
        torch.testing.assert_close(padded[0, :, :32, :48], images[0][0], rtol=0, atol=0)
        torch.testing.assert_close(padded[1, :, :48, :32], images[1][0], rtol=0, atol=0)
    torch.testing.assert_close(inputs["imgs_sizes"].as_tensor(), sizes.to(torch.int32))
    torch.testing.assert_close(
        inputs["num_frames"].as_tensor(), torch.tensor([2], dtype=torch.int32)
    )
    torch.testing.assert_close(
        _patchify_segments([actual], patch_dim=16), expected, rtol=0, atol=0
    )


@pytest.mark.parametrize(
    "sizes, error",
    [
        (torch.tensor([[16, 32]]), "describes"),
        (torch.tensor([16, 32]), "shape"),
        (torch.tensor([[15, 32], [16, 32]]), "not divisible"),
    ],
)
def test_size_aware_patchify_rejects_invalid_metadata(sizes, error):
    with pytest.raises(ValueError, match=error):
        _patchify_segments([torch.zeros(2, 3, 16, 32)], patch_dim=16, imgs_sizes=sizes)


def test_size_aware_patchify_preserves_pixel_gradients():
    pixels = torch.randn(2, 3, 32, 32, requires_grad=True)
    patches = _patchify_segments(
        [pixels], patch_dim=16, imgs_sizes=torch.tensor([[16, 32], [32, 16]])
    )
    patches.sum().backward()
    expected = torch.zeros_like(pixels)
    expected[0, :, :16, :] = 1
    expected[1, :, :, :16] = 1
    torch.testing.assert_close(pixels.grad, expected, rtol=0, atol=0)


@pytest.mark.parametrize("deduplicate", [False, True])
def test_sizes_follow_reordered_repeated_rows_and_consumer_layout(deduplicate):
    import pickle
    from copy import deepcopy

    from nemo_rl.data.multimodal_utils import PackedTensor

    pixels = torch.arange(2 * 3 * 32 * 32, dtype=torch.float32).reshape(2, 3, 32, 32)
    sizes = torch.tensor([[16, 32], [32, 16]])
    rows = []
    for i in range(2):
        row = extract_multimodal_model_inputs(
            PixtralProcessor(),
            {
                "pixel_values": pixels[i : i + 1].clone(),
                "imgs_sizes": sizes[i : i + 1],
                "input_ids": torch.tensor([[1]]),
            },
        )
        if deduplicate:
            for value in row.values():
                value.enable_deduplication()
        rows.append(row)
    batch = {
        key: PackedTensor.concat(
            [rows[0][key], deepcopy(rows[1][key]), deepcopy(rows[0][key])]
        ).slice([2, 1, 0])
        for key in rows[0]
    }
    batch = BatchedDataDict(pickle.loads(pickle.dumps(batch)))
    expected_sizes = sizes[[0, 1, 0]]
    expected_pixels = pixels[[0, 1, 0]]
    actual = batch.get_multimodal_dict(as_tensors=True)
    torch.testing.assert_close(
        actual["pixel_values"],
        _patchify_segments([expected_pixels], patch_dim=16, imgs_sizes=expected_sizes),
        rtol=0,
        atol=0,
    )
    padded = batch.get_multimodal_dict(
        as_tensors=True, pixel_preprocess_mode="pad_to_max_shape"
    )
    torch.testing.assert_close(padded["pixel_values"], expected_pixels, rtol=0, atol=0)
    # Selecting either consumer layout must not modify the stored raw frames.
    assert all(t.ndim == 4 for t in batch["pixel_values"].tensors)


@pytest.mark.parametrize("deduplicate", [False, True])
@pytest.mark.parametrize("size_key", ["image_sizes", "imgs_sizes"])
def test_message_log_applies_image_sizes_before_flattening(
    deduplicate: bool, size_key: str
) -> None:
    sizes = torch.tensor([[4, 6], [8, 2], [2, 2]])
    pixels = torch.arange(3 * 3 * 8 * 8, dtype=torch.float32).reshape(3, 3, 8, 8)
    processor = PixtralProcessor()
    processor.image_processor = SimpleNamespace(
        model_input_names=["pixel_values", "image_sizes"], patch_size=2
    )
    logs = []
    for start, end in [(0, 2), (2, 3)]:
        media = extract_multimodal_model_inputs(
            processor,
            {
                "input_ids": torch.tensor([[1]]),
                "pixel_values": pixels[start:end],
                size_key: sizes[start:end],
            },
        )
        assert "imgs_sizes" in media and "image_sizes" not in media
        if deduplicate:
            for value in media.values():
                value.enable_deduplication()
        logs.append([{"role": "user", "token_ids": torch.tensor([1]), **media}])
    # Include a text-only row to check alignment of missing media.
    logs.insert(1, [{"role": "user", "token_ids": torch.tensor([2])}])
    batch, _ = batched_message_log_to_flat_message(logs, {"token_ids": 0})
    actual = batch.get_multimodal_dict(as_tensors=True)["pixel_values"]
    assert actual.shape == (1, 11, 12)
    torch.testing.assert_close(actual, pack_images(pixels, sizes, patch_size=2))


def test_size_aware_patchify_rejects_mixed_raw_and_patchified_segments() -> None:
    pixels = PackedTensor(
        [torch.zeros(1, 4, 12), torch.zeros(1, 3, 4, 4)],
        0,
        preprocess_mode="patchify",
        preprocess_kwargs={"patch_dim": 2},
    )
    with pytest.raises(ValueError, match="mixes raw and already-patchified"):
        pixels.as_tensor(imgs_sizes=torch.tensor([[4, 4], [2, 4]]))


@pytest.fixture(
    scope="module",
    params=[
        "mistral-community/pixtral-12b",
        "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16",
        "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16",
    ],
)
def real_image_processor(request: pytest.FixtureRequest):
    return AutoProcessor.from_pretrained(request.param, trust_remote_code=True)


@pytest.mark.hf_gated
@pytest.mark.parametrize(
    "case, return_tensors",
    [("single", None), ("single", "pt"), ("mixed", None), ("equal", "pt")],
)
def test_real_processors_match_pack_images(
    real_image_processor, case: str, return_tensors: str | None
) -> None:
    processor = real_image_processor
    images = [
        Image.new("RGB", (112, 224), (20, 55, 200)),
        Image.new("RGB", (224, 112), (210, 10, 65)),
    ]
    if case == "single":
        images = images[:1]
    elif case == "equal":
        images = [images[0], images[0]]
    processed = dict(
        processor(
            text=processor.image_token * len(images),
            images=images,
            return_tensors=return_tensors,
        )
    )
    processed = _materialize_ragged_pixel_values(processed, processor)
    inputs = extract_multimodal_model_inputs(processor, processed)
    sizes = inputs["imgs_sizes"].as_tensor()
    pixels = inputs["pixel_values"]
    padded = pixels.as_tensor(mode="pad_to_max_shape")
    expected = pack_images(
        padded, sizes, patch_size=pixels.preprocess_kwargs["patch_dim"]
    )
    actual = BatchedDataDict(inputs).get_multimodal_dict(as_tensors=True)[
        "pixel_values"
    ]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # AutoModel explicitly selects padded output; patchification must not mutate it.
    actual_padded = BatchedDataDict(inputs).get_multimodal_dict(
        as_tensors=True, pixel_preprocess_mode="pad_to_max_shape"
    )["pixel_values"]
    torch.testing.assert_close(actual_padded, padded, rtol=0, atol=0)
