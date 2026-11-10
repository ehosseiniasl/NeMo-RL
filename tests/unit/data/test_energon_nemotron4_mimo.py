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

import logging
from copy import deepcopy
from io import BytesIO
from types import SimpleNamespace
from typing import Literal
from unittest.mock import patch

import pytest
import torch
from PIL import Image

pytest.importorskip("megatron.energon")

from megatron.energon.errors import FatalSampleError

from nemo_rl.data.energon.config import EnergonLoaderConfig, EnergonTaskEncoderConfig
from nemo_rl.data.energon.mimo_image_split import (
    FAILED_IMAGE_DOCUMENTS_KEY,
    SLOWEST_ENCODER_RANK_COST_KEY,
    EncoderShard,
    image_encoder_cost,
)
from nemo_rl.data.energon.multimodal.packing import pack_selected_samples
from nemo_rl.data.energon.multimodal.task_encoders.generic_sft import (
    HFMultimodalSFTProcessorAdapter,
)
from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_multimodal import (
    Nemotron4MultiModalTaskEncoder,
    NemotronOmniEncodedSFTSample,
)
from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_visual import (
    NemotronVisualPlan,
)
from nemo_rl.data.energon.multimodal.types import (
    CanonicalSFTSample,
    EncodedSFTSample,
    MediaRef,
)
from nemo_rl.data.energon.sft_dataloader import _task_encoder, _v2_topology
from nemo_rl.data.multimodal_utils import (
    IMAGE_TOKEN_PLACEMENT_KEY,
    MIMO_MEDIA_OUTPUT_COUNTS_KEY,
    PackedTensor,
)
from nemo_rl.distributed.batched_data_dict import BatchedDataDict

pytestmark = [pytest.mark.mcore, pytest.mark.usefixtures("energon_worker_context")]


def _encoder(
    role: str | None, dtype: torch.dtype | None = None
) -> Nemotron4MultiModalTaskEncoder:
    processor = SimpleNamespace(
        image_token_id=18,
        tokenizer=SimpleNamespace(
            pad_token_id=0, convert_tokens_to_ids=lambda token: 18
        ),
        apply_chat_template=lambda *args, **kwargs: "",
    )
    adapter = HFMultimodalSFTProcessorAdapter(
        processor=processor,
        max_sequence_length=128,
        add_bos=False,
        add_eos=False,
        add_generation_prompt=False,
    )
    return Nemotron4MultiModalTaskEncoder(
        adapter=adapter,
        cooker_functions=[],
        include_source_ids=True,
        tokenizer=processor.tokenizer,
        patch_dim=2,
        temporal_patch_size=2,
        video_min_num_frames=2,
        video_max_num_frames=2,
        mimo_role=role,
        pixel_transport_dtype=dtype,
    )


def test_language_video_uses_plan_without_reading_payload() -> None:
    class LazyVideo:
        def get(self, sample: object) -> None:
            pytest.fail("Language loaders must not read video payloads.")

    encoder = _encoder("language")
    plan = NemotronVisualPlan(
        message_index=0,
        media_index=0,
        modality="video",
        patch_sizes=((2, 2), (2, 2)),
        embedding_widths=(1,),
        frame_timestamps=(0.25, 0.75),
    )
    values, width = encoder._multimodal_adapter._process_media(
        MediaRef("video", LazyVideo()), plan, object()
    )
    assert width == 1
    assert values["pixel_values"].tensors[0].is_meta
    assert values["imgs_sizes"].as_tensor().tolist() == [[4, 4], [4, 4]]
    assert values["num_frames"].as_tensor().tolist() == [2]
    assert values[MIMO_MEDIA_OUTPUT_COUNTS_KEY].as_tensor().tolist() == [1]


@pytest.mark.parametrize("role", [None, "encoder", "language"])
def test_image_output_counts_follow_mimo_role(role: str | None) -> None:
    encoder = _encoder(role)
    plan = NemotronVisualPlan(
        message_index=0,
        media_index=0,
        modality="image",
        patch_sizes=((4, 2),),
        embedding_widths=(2,),
    )
    values, width = encoder._multimodal_adapter._process_media(
        MediaRef("image", Image.new("RGB", (8, 4))), plan, object()
    )
    assert width == 2
    assert values["imgs_sizes"].as_tensor().tolist() == [[4, 8]]
    if role is None:
        assert MIMO_MEDIA_OUTPUT_COUNTS_KEY not in values
    else:
        assert values[MIMO_MEDIA_OUTPUT_COUNTS_KEY].as_tensor().tolist() == [2]


@pytest.mark.parametrize("dtype", [None, torch.float32, torch.bfloat16])
def test_pixels_cast_before_transport_preserves_geometry(
    dtype: torch.dtype | None,
) -> None:
    encoder = _encoder("encoder", dtype)
    normalized = torch.linspace(-2, 2, 48).reshape(1, 3, 4, 4)
    pixels = PackedTensor(
        [normalized, torch.empty_like(normalized, device="meta"), None],
        dim_to_pack=0,
        preprocess_mode="patchify",
        preprocess_kwargs={"patch_dim": 2},
    )
    sizes = PackedTensor(
        [torch.tensor([[4, 4]], dtype=torch.int32), None, None], dim_to_pack=0
    )
    ids = torch.tensor([[1, 2], [3, 4], [5, 6]])
    batch = BatchedDataDict(
        {"input_ids": ids, "pixel_values": pixels, "imgs_sizes": sizes}
    )
    assert encoder.encode_batch(batch) is batch
    converted = batch["pixel_values"]
    expected_dtype = dtype or torch.float32
    torch.testing.assert_close(converted.tensors[0], normalized.to(expected_dtype))
    assert converted.tensors[1].is_meta
    assert converted.tensors[2] is None
    assert converted.preprocess_mode == "patchify"
    assert converted.preprocess_kwargs == {"patch_dim": 2}
    assert converted.dim_to_pack == 0
    assert converted.tensors[0].numel() * converted.tensors[0].element_size() == (
        96 if dtype == torch.bfloat16 else 192
    )
    assert normalized.dtype == torch.float32
    assert batch["imgs_sizes"].tensors[0].dtype == torch.int32
    assert batch["input_ids"] is ids


@pytest.mark.parametrize("packed", [False, True])
def test_language_batch_combines_real_images_and_meta_video(packed: bool) -> None:
    encoder = _encoder("language")
    samples = []
    for index, device in enumerate(["cpu", "meta"]):
        samples.append(
            EncodedSFTSample(
                __key__=str(index),
                __restore_key__=(str(index),),
                message_log=[
                    {
                        "role": "assistant",
                        "token_ids": torch.tensor([1, 2, 3]),
                        "token_loss_mask": torch.tensor([0.0, 1.0, 1.0]),
                        "pixel_values": PackedTensor(
                            torch.empty((1, 3, 4, 4), device=device), dim_to_pack=0
                        ),
                    }
                ],
                length=3,
                packing_cost=3,
                loss_multiplier=1.0,
                group_key=("visual",),
                sample_key=str(index),
            )
        )
    rows = (
        [
            pack_selected_samples(
                samples, pack_capacity=16, sequence_length_pad_multiple=4
            )
        ]
        if packed
        else samples
    )
    batch = encoder.batch(rows)
    pixels = [
        message["pixel_values"] for sample in samples for message in sample.message_log
    ]
    assert all(value.tensors[0].is_meta for value in pixels)
    if packed:
        assert batch["input_lengths"].tolist() == [8]
        assert batch["input_ids"].tolist() == [[1, 2, 3, 0, 1, 2, 3, 0]]
        assert batch["cu_seqlens_padded"].as_tensor().tolist() == [0, 4, 8]
    else:
        assert batch["source_ids"] == ["0", "1"]
        assert len(batch["message_log"]) == 2


@pytest.mark.parametrize("role", ["encoder", "language"])
def test_nm4_loader_passes_role_and_precision(
    role: Literal["encoder", "language"],
) -> None:
    adapter = _encoder(None)._multimodal_adapter
    config = EnergonLoaderConfig(
        model_family="nemotron",
        task_encoder=EnergonTaskEncoderConfig(name="nemotron4_multimodal"),
    )
    encoder = _task_encoder(
        loader_config=config,
        adapter=HFMultimodalSFTProcessorAdapter(
            processor=adapter.processor,
            max_sequence_length=128,
            add_bos=False,
            add_eos=False,
            add_generation_prompt=False,
        ),
        include_source_ids=True,
        max_sequence_length=128,
        tokenizer=adapter.processor.tokenizer,
        only_unmask_final=False,
        mimo_role=role,
        pixel_transport_dtype=torch.bfloat16,
        sequence_length_pad_multiple=1,
    )
    assert encoder._mimo_role == role
    assert encoder._multimodal_adapter.mimo_role == role
    assert encoder._pixel_transport_dtype == torch.bfloat16


def test_generic_loader_supports_mimo_role_without_nm4_options() -> None:
    config = EnergonLoaderConfig(model_family="qwen")
    encoder = _task_encoder(
        loader_config=config,
        adapter=object(),
        include_source_ids=True,
        max_sequence_length=128,
        tokenizer=SimpleNamespace(pad_token_id=0),
        only_unmask_final=False,
        mimo_role="encoder",
        sequence_length_pad_multiple=1,
    )
    assert encoder.adapter is not None
    with pytest.raises(ValueError, match="pixel_transport_dtype requires"):
        _task_encoder(
            loader_config=config,
            adapter=object(),
            include_source_ids=True,
            max_sequence_length=128,
            tokenizer=SimpleNamespace(pad_token_id=0),
            only_unmask_final=False,
            mimo_role="encoder",
            pixel_transport_dtype=torch.bfloat16,
            sequence_length_pad_multiple=1,
        )


def test_role_loader_states_have_distinct_identities() -> None:
    config = EnergonLoaderConfig(model_family="nemotron")
    ordinary, language, encoder = [
        _v2_topology(
            loader_config=config,
            placement_fingerprint="placement",
            logical_rank=0,
            logical_world_size=1,
            state_identity=role,
        )
        for role in (None, "language", "encoder")
    ]
    assert "state_identity" not in ordinary
    assert language != encoder != ordinary
    assert (
        _encoder(None)._multimodal_adapter.fingerprint
        != _encoder("language")._multimodal_adapter.fingerprint
    )


@pytest.mark.parametrize("role", [None, "encoder", "language"])
def test_packed_rows_use_source_lengths_in_every_role(role: str | None) -> None:
    encoder = _encoder(role)
    samples = [
        EncodedSFTSample(
            __key__=str(index),
            __restore_key__=(str(index),),
            message_log=[
                {
                    "role": "assistant",
                    "token_ids": torch.arange(1, length + 1),
                    "token_loss_mask": torch.ones(length),
                }
            ],
            length=length,
            packing_cost=length,
            loss_multiplier=1.0,
            group_key=("text",),
            sample_key=str(index),
        )
        for index, length in enumerate([5, 3, 3])
    ]
    packs = [
        pack_selected_samples(
            samples[:2], pack_capacity=128, sequence_length_pad_multiple=4
        ),
        pack_selected_samples(
            samples[2:], pack_capacity=128, sequence_length_pad_multiple=4
        ),
    ]
    batch = encoder.batch(packs)
    assert batch["input_ids"].shape == (2, 12)
    assert batch["input_lengths"].tolist() == [12, 4]
    assert batch.slice(0, 1)["cu_seqlens"].as_tensor().tolist() == [0, 5, 8]
    assert batch.slice(0, 1)["cu_seqlens_padded"].as_tensor().tolist() == [0, 8, 12]
    assert batch.slice(1, 2)["cu_seqlens_padded"].as_tensor().tolist() == [0, 4]
    assert batch["token_mask"][1, 3:].count_nonzero() == 0


_IMAGE_TOKEN = 9


def _split_encoder(shard: EncoderShard | None) -> Nemotron4MultiModalTaskEncoder:
    tokenizer = SimpleNamespace(
        pad_token_id=0,
        unk_token_id=None,
        convert_tokens_to_ids=lambda token: _IMAGE_TOKEN if token == "<image>" else 1,
    )
    processor = SimpleNamespace(
        tokenizer=tokenizer,
        image_token_id=_IMAGE_TOKEN,
        apply_chat_template=lambda *args, **kwargs: "",
    )
    adapter = HFMultimodalSFTProcessorAdapter(
        processor=processor,
        max_sequence_length=128,
        add_bos=False,
        add_eos=False,
        add_generation_prompt=False,
    )
    return Nemotron4MultiModalTaskEncoder(
        adapter=adapter,
        cooker_functions=[],
        include_source_ids=True,
        tokenizer=tokenizer,
        patch_dim=2,
        temporal_patch_size=2,
        video_min_num_frames=2,
        video_max_num_frames=2,
        mimo_role="encoder",
        mimo_encoder_shard=shard,
        encoder_media_split_frame_weight=0,
    )


def _image_sample(
    encoder: Nemotron4MultiModalTaskEncoder,
    key: str,
    tokens: list[int],
    images: list[tuple[int, int]],
) -> EncodedSFTSample:
    """One sample with images decoded by the task encoder's own media path."""
    media: dict[str, list[PackedTensor]] = {}
    for index, (patch_width, patch_height) in enumerate(images):
        plan = NemotronVisualPlan(
            message_index=0,
            media_index=index,
            modality="image",
            patch_sizes=((patch_width, patch_height),),
            embedding_widths=(patch_width * patch_height // 4,),
        )
        pixels = Image.new(
            "RGB", (patch_width * 2, patch_height * 2), (index * 40, 90, 200)
        )
        values, _ = encoder._multimodal_adapter._process_media(
            MediaRef("image", pixels), plan, object()
        )
        for name, value in values.items():
            media.setdefault(name, []).append(value)
    message = {
        "role": "assistant",
        "token_ids": torch.tensor(tokens),
        "token_loss_mask": torch.ones(len(tokens)),
        **{name: PackedTensor.merge_segments(values) for name, values in media.items()},
    }
    return EncodedSFTSample(
        __key__=key,
        __restore_key__=(key,),
        message_log=[message],
        length=len(tokens),
        packing_cost=len(tokens),
        loss_multiplier=1.0,
        group_key=("visual",),
        sample_key=key,
    )


def test_encoder_shards_split_a_real_pack_and_keep_the_text() -> None:
    """Shard task encoders of one lane batch the same pack; joined media = the whole pack."""
    unsplit = _split_encoder(None)
    shards = [_split_encoder(EncoderShard(index=index, count=2)) for index in range(2)]
    image = _IMAGE_TOKEN
    # Images of 8, 4 and 16 patches; 2, 1 and 4 output rows after the pixel shuffle.
    samples = [
        _image_sample(unsplit, "a", [5, image, image, 6, image], [(4, 2), (2, 2)]),
        _image_sample(unsplit, "b", [7, image, image, image, image, 8], [(4, 4)]),
    ]
    pack = pack_selected_samples(
        samples, pack_capacity=16, sequence_length_pad_multiple=4
    )
    full = unsplit.encode_batch(unsplit.batch([deepcopy(pack)]))
    parts = [shard.encode_batch(shard.batch([deepcopy(pack)])) for shard in shards]

    for part in parts:
        for key in ("input_ids", "input_lengths", "token_mask", "sample_mask"):
            assert torch.equal(part[key], full[key]), key
        assert part["cu_seqlens"].as_tensor().tolist() == (
            full["cu_seqlens"].as_tensor().tolist()
        )
        assert part["source_ids"] == full["source_ids"]
    # The cut [8, 4 | 16] has the smallest maximum cost.
    assert parts[0]["imgs_sizes"].as_tensor().tolist() == [[4, 8], [4, 4]]
    assert parts[1]["imgs_sizes"].as_tensor().tolist() == [[8, 8]]
    for key, dim in (
        ("pixel_values", 1),
        ("imgs_sizes", 0),
        ("num_frames", 0),
        (MIMO_MEDIA_OUTPUT_COUNTS_KEY, 0),
    ):
        joined = torch.cat([part[key].as_tensor() for part in parts], dim=dim)
        assert torch.equal(joined, full[key].as_tensor()), key


# ── own images: each encoder rank decodes only the images it encodes ────────


def _png(width: int, height: int, color: tuple[int, int, int]) -> bytes:
    data = BytesIO()
    Image.new("RGB", (width, height), color).save(data, format="PNG")
    return data.getvalue()


def _video(frames: int) -> MediaRef:
    """A decoded 4 x 4 video at 2 frames per second; frames differ."""
    pixels = torch.arange(frames * 48, dtype=torch.uint8).reshape(frames, 3, 4, 4)
    return MediaRef("video", pixels * 5, (("video_fps", 2.0),))


def _video_plan(frames: int, media_index: int = 0) -> NemotronVisualPlan:
    return NemotronVisualPlan(
        message_index=0,
        media_index=media_index,
        modality="video",
        patch_sizes=((2, 2),) * frames,
        embedding_widths=(1,) * frames,
        frame_timestamps=tuple(frame / 2 for frame in range(frames)),
    )


def _image_plan(width: int, height: int, media_index: int) -> NemotronVisualPlan:
    return NemotronVisualPlan(
        message_index=0,
        media_index=media_index,
        modality="image",
        patch_sizes=((width, height),),
        embedding_widths=(width,),
    )


def _own_image_document(
    key: str, media: list[MediaRef], plans: list[NemotronVisualPlan]
) -> NemotronOmniEncodedSFTSample:
    """A document before postencode: one compact placeholder per image."""
    widths = [width for plan in plans for width in plan.embedding_widths]
    tokens = torch.tensor([5, *[7] * len(widths), 6])
    return NemotronOmniEncodedSFTSample(
        __key__=key,
        __restore_key__=(key,),
        message_log=[
            {
                "role": "assistant",
                "token_ids": tokens,
                "token_loss_mask": torch.ones(len(tokens)),
                "visual_placeholder_positions": list(range(1, len(widths) + 1)),
            }
        ],
        length=len(tokens),
        packing_cost=2 + sum(widths),
        loss_multiplier=1.0,
        group_key=("visual",),
        sample_key=key,
        pending_sample=CanonicalSFTSample(
            __key__=key, __restore_key__=(key,), messages=[], media=media, tools=None
        ),
        visual_plans=tuple(plans),
        audio_plans=(),
    )


def _pixels_per_image(batch: BatchedDataDict) -> list[torch.Tensor]:
    """The micro-batch's patchified pixels: one tensor per image or video frame."""
    value = batch.get("pixel_values")
    pixels = None if value is None else value.as_tensor()
    if pixels is None:
        return []
    patches = [int(h * w) // 4 for h, w in batch["imgs_sizes"].as_tensor()]
    return list(pixels.split(patches, dim=1))


@pytest.mark.parametrize("count", [2, 3])
def test_own_image_decode_joins_back_to_the_full_decode(count: int) -> None:
    """The own images of all encoder ranks join back to the full decode.

    Image costs 166, 169 x 4 (video frames), 181: largest first beats the
    contiguous cut, so the encoder ranks hold images that are not contiguous.
    The image_token_placement puts the encoder rows back in media order.
    """
    documents = [
        _own_image_document(
            "a",
            [MediaRef("image", _png(2, 2, (200, 10, 30))), _video(4)],
            [_image_plan(1, 1, 0), _video_plan(4, 1)],
        ),
        _own_image_document(
            "b", [MediaRef("image", _png(8, 8, (0, 90, 250)))], [_image_plan(4, 4, 0)]
        ),
    ]
    microbatch = pack_selected_samples(
        documents, pack_capacity=64, sequence_length_pad_multiple=4
    )
    unsplit = _split_encoder(None)
    full = unsplit.batch(
        [
            pack_selected_samples(
                [
                    unsplit._multimodal_adapter.postencode(document)
                    for document in documents
                ],
                pack_capacity=64,
                sequence_length_pad_multiple=4,
            )
        ]
    )
    parts = [
        encoder.encode_batch(encoder.batch([deepcopy(microbatch)]))
        for encoder in (
            _split_encoder(EncoderShard(index, count, decode_only_own_images=True))
            for index in range(count)
        )
    ]
    placement = parts[0][IMAGE_TOKEN_PLACEMENT_KEY].as_tensor()
    assert placement[:, 0].tolist() != sorted(placement[:, 0].tolist())
    rank_costs = []
    for part in parts:
        for key in ("input_ids", "token_mask"):
            assert torch.equal(part[key], full[key]), key
        assert part["source_ids"] == full["source_ids"]
        assert part[FAILED_IMAGE_DOCUMENTS_KEY] == [[]]
        assert torch.equal(part[IMAGE_TOKEN_PLACEMENT_KEY].as_tensor(), placement)
        images = _pixels_per_image(part)
        assert int(part["num_frames"].as_tensor().sum()) == len(images)
        rank_costs.append(sum(image_encoder_cost(image.shape[1]) for image in images))
    assert parts[0][SLOWEST_ENCODER_RANK_COST_KEY].tolist() == [max(rank_costs)]
    # The LLM gets the images in encoder rank order; the first image token slots
    # sort them back into media order.
    images_in_rank_order = [
        image for part in parts for image in _pixels_per_image(part)
    ]
    media_order = [images_in_rank_order[i] for i in placement[:, 0].argsort().tolist()]
    assert len(media_order) == len(_pixels_per_image(full)) == 6
    for got, want in zip(media_order, _pixels_per_image(full), strict=True):
        assert torch.equal(got, want)
    counts = [part[MIMO_MEDIA_OUTPUT_COUNTS_KEY].as_tensor() for part in parts]
    assert torch.cat(counts).tolist() == placement[:, 1].tolist()
    assert placement[:, 1].sum() == (full["input_ids"] == _IMAGE_TOKEN).sum()


def test_an_own_image_decode_error_stops_the_loader() -> None:
    microbatch = pack_selected_samples(
        [_own_image_document("v", [_video(4)], [_video_plan(4)])],
        pack_capacity=64,
        sequence_length_pad_multiple=4,
    )
    encoder = _split_encoder(EncoderShard(0, 2, decode_only_own_images=True))
    adapter = encoder._multimodal_adapter
    # A recoverable error would make Energon skip the batch on this encoder rank only.
    with (
        patch.object(adapter, "postencode", side_effect=ValueError("bad media")),
        pytest.raises(FatalSampleError, match="bad media"),
    ):
        encoder.batch([microbatch])


def _only_segment(value: PackedTensor) -> torch.Tensor:
    """The one segment of a decoded media item (frames first)."""
    (tensor,) = value.tensors
    assert tensor is not None
    return tensor


def test_a_failed_own_decode_gives_black_frames_and_one_warning(caplog) -> None:
    class Unreadable:
        def get(self, sample: object) -> None:
            raise OSError("unreadable")

    adapter = _split_encoder(None)._multimodal_adapter
    plan, bad = _image_plan(4, 2, 0), MediaRef("image", Unreadable())
    sample = SimpleNamespace(__key__="bad")
    # The adapter does not read media without owned frames.
    assert adapter._process_owned_frames(bad, plan, sample, []) == ({}, True)
    with caplog.at_level(logging.WARNING):
        black, decoded = adapter._process_owned_frames(bad, plan, sample, [0])
    assert not decoded
    assert [record.levelno for record in caplog.records] == [logging.WARNING]
    image = MediaRef("image", Image.new("RGB", (8, 4)))
    expected, _ = adapter._process_media(image, plan, sample)
    for key, value in expected.items():
        assert torch.equal(_only_segment(black[key]), _only_segment(value)), key
    video, _ = adapter._process_owned_frames(
        MediaRef("video", b"not a video"), _video_plan(4), sample, [1, 2]
    )
    black_frame = _only_segment(black["pixel_values"])[:, :, :4, :4]
    assert torch.equal(
        _only_segment(video["pixel_values"]), black_frame.expand(2, -1, -1, -1)
    )
