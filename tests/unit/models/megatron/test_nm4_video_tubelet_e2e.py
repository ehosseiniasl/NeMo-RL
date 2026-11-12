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

"""NM4 video tubelets end to end on CPU: task encoder payload into the MIMO vision encoder.

The Nemotron4 task encoder (T=2) decodes a mixed image + video micro-batch, as one
encoder rank, as encoder ranks that each decode their own tubelets, and as encoder
ranks of the contiguous media split. ``_mimo_encoder_batch`` turns each batch into
the encoder payload, and the Bridge ``Nemotron4MIMOVisionEncoder`` that the NM4
provider spec builds encodes it. Only the ViT transformer stack (TE attention) is
replaced, by a per-token stand-in; the patch embeddings, ``ln_pre``, 2D RoPE and the
2x2 merger are the real modules.
"""

from __future__ import annotations

import importlib.util
import os
from copy import deepcopy
from io import BytesIO

import pytest
import torch

# Collection happens before pytest applies the mcore marker filter.
pytest.importorskip("megatron.bridge")
pytest.importorskip("megatron.energon")

pytestmark = pytest.mark.mcore

from PIL import Image  # noqa: E402

from nemo_rl.data.energon.mimo_image_split import EncoderShard  # noqa: E402
from nemo_rl.data.energon.multimodal.packing import (  # noqa: E402
    pack_selected_samples,
)
from nemo_rl.data.energon.multimodal.task_encoders.generic_sft import (  # noqa: E402
    HFMultimodalSFTProcessorAdapter,
)
from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_multimodal import (  # noqa: E402
    Nemotron4MultiModalTaskEncoder,
    NemotronOmniEncodedSFTSample,
)
from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_visual import (  # noqa: E402
    NemotronVisualPlan,
)
from nemo_rl.data.energon.multimodal.types import (  # noqa: E402
    CanonicalSFTSample,
    MediaRef,
)
from nemo_rl.data.multimodal_utils import (  # noqa: E402
    IMAGE_TOKEN_PLACEMENT_KEY,
    MIMO_MEDIA_OUTPUT_COUNTS_KEY,
)
from nemo_rl.models.megatron.data import ProcessedMicrobatch  # noqa: E402
from nemo_rl.models.megatron.train import (  # noqa: E402
    _check_mimo_encoder_rows,
    _mimo_encoder_batch,
)

PATCH = 14
TEMPORAL = 2
_IMAGE_TOKEN = 9


@pytest.fixture(scope="module")
def nm4():
    if importlib.util.find_spec("megatron.core.models.hybrid.shortcut_block") is None:
        pytest.skip("Nemotron4 requires its MCore fork")
    from megatron.bridge.models.nemotron4 import (
        Nemotron4VLModelProvider,
        modeling_nemotron4_vl,
    )

    return Nemotron4VLModelProvider, modeling_nemotron4_vl


# ── the encoder ─────────────────────────────────────────────────────────────


class _PerTokenBlock(torch.nn.Module):
    """CPU stand-in for the ViT ``TransformerBlock``: per token, uses its RoPE row.

    It checks that RoPE and the THD boundaries describe the same tokens it gets.
    """

    def __init__(self, config, spec=None, **kwargs) -> None:
        del spec, kwargs
        super().__init__()
        self.config = config
        self.calls: list = []

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        rotary_pos_emb=None,
        packed_seq_params=None,
        **kwargs,
    ):
        tokens = hidden_states.shape[0]
        assert rotary_pos_emb.shape[0] == tokens
        assert int(packed_seq_params.cu_seqlens_q[-1]) == tokens
        self.calls.append(packed_seq_params.cu_seqlens_q.tolist())
        angles = rotary_pos_emb.reshape(tokens, 1, -1).sum(-1, keepdim=True)
        return torch.tanh(hidden_states) + angles.to(hidden_states.dtype)


_NVTE_ATTENTION_VARIABLES = (
    "NVTE_FLASH_ATTN",
    "NVTE_FUSED_ATTN",
    "NVTE_UNFUSED_ATTN",
    "NVTE_FLASH_ATTN_V2",
    "NVTE_FLASH_ATTN_V3",
    "NVTE_FLASH_ATTN_V4",
)


@pytest.fixture(autouse=True)
def _restore_nvte_attention_variables():
    """Restore the NVTE attention variables after each test of this module.

    Building the vision module calls Megatron-Core's set_attention_backend, which
    writes these variables into os.environ for the whole process. Left set, they
    reach the Ray workers of later tests in the same pytest process (for example
    NVTE_FUSED_ATTN=0 against an attention_backend=auto model).
    """
    saved = {name: os.environ.get(name) for name in _NVTE_ATTENTION_VARIABLES}
    yield
    for name, value in saved.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


def _build_encoder(nm4, monkeypatch, temporal: int = TEMPORAL):
    """The MIMO vision encoder from the NM4 provider spec (tiny config, CPU)."""
    from megatron.core.models.vision import vit_model

    provider_cls, _ = nm4
    monkeypatch.setattr(vit_model, "TransformerBlock", _PerTokenBlock)
    monkeypatch.setattr(vit_model, "_NORM_IMPL", vit_model._TorchNorm)
    provider = provider_cls(
        hybrid_layer_pattern="M-*EME",
        hidden_size=128,
        ffn_hidden_size=256,
        num_attention_heads=4,
        kv_channels=32,
        vocab_size=128,
        num_moe_experts=4,
        moe_router_topk=2,
        moe_ffn_hidden_size=128,
        moe_latent_size=64,
        moe_shared_expert_intermediate_size=128,
        vision_num_layers=1,
        vision_hidden_size=64,
        vision_ffn_hidden_size=128,
        vision_num_attention_heads=4,
        vision_kv_channels=16,
        patch_dim=PATCH,
        video_temporal_patch_size=temporal,
    )
    spec = provider.build_mimo_modality_submodules_spec()["images"]
    spec = spec.submodules["encoders"]["pixtral"]
    torch.manual_seed(0)
    encoder = spec.module(**spec.params).float().eval()
    # Random weights, so that a wrong frame grouping cannot look right.
    with torch.no_grad():
        for parameter in encoder.parameters():
            parameter.normal_(0.0, 0.05)
        if temporal > 1:
            # The derived start value of the video embedder (contract: W / T per frame).
            image_weight = encoder.patch_embed.proj.weight
            encoder.video_patch_embed.proj.weight.copy_(
                torch.cat([image_weight / temporal] * temporal, dim=1)
            )
    return encoder


def _mimo_model(encoder):
    from types import SimpleNamespace

    return SimpleNamespace(
        modality_submodules={"images": SimpleNamespace(encoders={"pixtral": encoder})}
    )


def _microbatch(batch) -> ProcessedMicrobatch:
    input_ids = batch["input_ids"]
    return ProcessedMicrobatch(
        data_dict=batch,
        input_ids=input_ids,
        input_ids_cp_sharded=input_ids,
        attention_mask=None,
        position_ids=None,
        packed_seq_params=None,
        cu_seqlens_padded=None,
    )


def _encode(encoder, batch) -> tuple[dict, torch.Tensor]:
    """The payload of ``batch`` and the encoder rows ``[rows, hidden]``."""
    microbatch = _microbatch(batch)
    payload = _mimo_encoder_batch(microbatch, _mimo_model(encoder))
    inputs = payload["modality_inputs"]["images"]["pixtral"]
    with torch.no_grad():
        output = encoder(**inputs)
    assert output.shape[0] == 1
    rows = output[0]
    # The nemo_rl row check of the training forward step.
    _check_mimo_encoder_rows({"images": rows}, microbatch, require_counts=True)
    return inputs, rows


# ── the data side ───────────────────────────────────────────────────────────


def _task_encoder(shard: EncoderShard | None) -> Nemotron4MultiModalTaskEncoder:
    from types import SimpleNamespace

    tokenizer = SimpleNamespace(
        pad_token_id=0,
        unk_token_id=None,
        convert_tokens_to_ids=lambda token: _IMAGE_TOKEN if token == "<image>" else 1,
    )
    processor = SimpleNamespace(
        image_token_id=_IMAGE_TOKEN,
        tokenizer=tokenizer,
        apply_chat_template=lambda *args, **kwargs: "",
    )
    adapter = HFMultimodalSFTProcessorAdapter(
        processor=processor,
        max_sequence_length=512,
        add_bos=False,
        add_eos=False,
        add_generation_prompt=False,
    )
    return Nemotron4MultiModalTaskEncoder(
        adapter=adapter,
        cooker_functions=[],
        include_source_ids=True,
        tokenizer=tokenizer,
        patch_dim=PATCH,
        temporal_patch_size=TEMPORAL,
        video_min_num_frames=2,
        video_max_num_frames=12,
        mimo_role="encoder",
        mimo_encoder_shard=shard,
        encoder_media_split_frame_weight=0,
    )


def _image(width: int, height: int, seed: int) -> tuple[MediaRef, tuple[int, int]]:
    """A PNG of ``width`` x ``height`` patches; returns it and its patch size."""
    generator = torch.Generator().manual_seed(seed)
    pixels = torch.randint(
        0, 256, (height * PATCH, width * PATCH, 3), generator=generator
    )
    data = BytesIO()
    Image.fromarray(pixels.to(torch.uint8).numpy()).save(data, format="PNG")
    return MediaRef("image", data.getvalue()), (width, height)


def _video(frames: int, side: int, seed: int) -> MediaRef:
    """A decoded video of ``side`` x ``side`` patches at 2 frames per second."""
    generator = torch.Generator().manual_seed(seed)
    pixels = torch.randint(
        0, 256, (frames, 3, side * PATCH, side * PATCH), generator=generator
    )
    return MediaRef("video", pixels.to(torch.uint8), (("video_fps", 2.0),))


def _image_plan(size: tuple[int, int], media_index: int) -> NemotronVisualPlan:
    width, height = size
    return NemotronVisualPlan(
        message_index=0,
        media_index=media_index,
        modality="image",
        patch_sizes=(size,),
        embedding_widths=((width // 2) * (height // 2),),
    )


def _video_plan(frames: int, side: int, media_index: int) -> NemotronVisualPlan:
    """One patch size per frame, one merged grid per tubelet of T frames."""
    return NemotronVisualPlan(
        message_index=0,
        media_index=media_index,
        modality="video",
        patch_sizes=((side, side),) * frames,
        embedding_widths=((side // 2) ** 2,) * (frames // TEMPORAL),
        frame_timestamps=tuple(frame / 2 for frame in range(frames)),
    )


def _document(
    key: str, media: list[MediaRef], plans: list[NemotronVisualPlan]
) -> NemotronOmniEncodedSFTSample:
    """A document before postencode: one compact placeholder per image or tubelet."""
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


def _documents() -> list[NemotronOmniEncodedSFTSample]:
    """Image, video, image, video, video: 1 + 3 + 1 + 2 + 1 = 8 media units.

    The non-square image (4 x 2 patches) catches a swapped (h, w); the videos
    have different sizes, so a tubelet built from frames of two videos fails.
    """
    wide, wide_size = _image(4, 2, seed=1)
    small, small_size = _image(2, 2, seed=2)
    return [
        _document(
            "a",
            [wide, _video(6, 4, seed=3)],
            [_image_plan(wide_size, 0), _video_plan(6, 4, 1)],
        ),
        _document(
            "b",
            [small, _video(4, 2, seed=4)],
            [_image_plan(small_size, 0), _video_plan(4, 2, 1)],
        ),
        _document("c", [_video(2, 6, seed=5)], [_video_plan(2, 6, 0)]),
    ]


def _counts(batch) -> list[int]:
    value = batch.get(MIMO_MEDIA_OUTPUT_COUNTS_KEY)
    tensor = None if value is None else value.as_tensor()
    return [] if tensor is None else tensor.reshape(-1).tolist()


def _pack(documents):
    return pack_selected_samples(
        documents, pack_capacity=512, sequence_length_pad_multiple=4
    )


def _full_batch():
    task_encoder = _task_encoder(None)
    adapter = task_encoder._multimodal_adapter
    decoded = [adapter.postencode(document) for document in _documents()]
    return task_encoder.encode_batch(task_encoder.batch([_pack(decoded)]))


# ── tests ───────────────────────────────────────────────────────────────────


def test_one_encoder_rank_rows_match_the_placeholders(nm4, monkeypatch) -> None:
    """One rank encodes the whole micro-batch: one merged grid per image or tubelet."""
    encoder = _build_encoder(nm4, monkeypatch)
    full = _full_batch()
    inputs, rows = _encode(encoder, full)

    # The payload is per frame: 588 features per patch, one imgs_sizes row per frame,
    # num_frames per occurrence in media order.
    assert inputs["x"].shape[-1] == 3 * PATCH * PATCH
    assert inputs["num_frames"].tolist() == [1, 6, 1, 4, 2]
    assert inputs["imgs_sizes"].shape[0] == 14
    # Per image or tubelet: 2, 4 x 3, 1, 1 x 2, 9 merged rows.
    assert _counts(full) == [2, 4, 4, 4, 1, 1, 1, 9]
    placeholders = int((full["input_ids"] == _IMAGE_TOKEN).sum())
    assert rows.shape[0] == sum(_counts(full)) == placeholders == 26
    # THD boundaries: one segment per image or tubelet (one frame's patches each).
    assert encoder.decoder.calls[-1] == [0, 8, 24, 40, 56, 60, 64, 68, 104]


def test_tubelets_encode_as_their_mean_frames(nm4, monkeypatch) -> None:
    """With the derived video embedder, a tubelet encodes as the mean of its frames.

    This fixes the grouping end to end: consecutive frames of one video, in time
    order, frame-major features, and the output in media order.
    """
    from megatron.bridge.models.nemotron4.modeling_nemotron4_vl import (
        _build_vision_packed_seq_params,
    )

    encoder = _build_encoder(nm4, monkeypatch)
    inputs, rows = _encode(encoder, _full_batch())

    sizes = inputs["imgs_sizes"].cpu()
    lengths = [int(h // PATCH) * int(w // PATCH) for h, w in sizes.tolist()]
    frames = list(inputs["x"].split(lengths, dim=1))
    mean_frames, mean_sizes, first = [], [], 0
    for count in inputs["num_frames"].tolist():
        step = 1 if count == 1 else TEMPORAL
        for start in range(first, first + count, step):
            mean_frames.append(torch.stack(frames[start : start + step]).mean(0))
            mean_sizes.append(sizes[start])
        first += count
    mean_sizes = torch.stack(mean_sizes)
    with torch.no_grad():
        reference = encoder(
            torch.cat(mean_frames, dim=1),
            mean_sizes,
            _build_vision_packed_seq_params(mean_sizes, PATCH, torch.device("cpu")),
        )[0]
    torch.testing.assert_close(rows, reference, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("own_decode", [True, False], ids=["own_tubelets", "range"])
@pytest.mark.parametrize("count", [2, 3, 5])
def test_encoder_ranks_join_back_to_one_rank(
    nm4, monkeypatch, own_decode: bool, count: int
) -> None:
    """Each encoder rank's rows match its counts; joined, they are the one-rank rows.

    With own-tubelet decode, the image token placement puts the rank-order units
    back in media order. With the range split, the ranks hold contiguous ranges.
    """
    encoder = _build_encoder(nm4, monkeypatch)
    full = _full_batch()
    _, full_rows = _encode(encoder, full)
    full_units = list(full_rows.split(_counts(full)))

    if own_decode:
        microbatch = _pack(_documents())
    else:
        unsplit = _task_encoder(None)
        microbatch = _pack(
            [unsplit._multimodal_adapter.postencode(d) for d in _documents()]
        )
    units, placement = [], None
    for index in range(count):
        task_encoder = _task_encoder(
            EncoderShard(index, count, decode_only_own_images=own_decode)
        )
        part = task_encoder.encode_batch(task_encoder.batch([deepcopy(microbatch)]))
        assert torch.equal(part["input_ids"], full["input_ids"])
        counts = _counts(part)
        if not counts:
            continue
        inputs, rows = _encode(encoder, part)
        # Every occurrence of the rank is an image or whole tubelets.
        assert all(n == 1 or n % TEMPORAL == 0 for n in inputs["num_frames"].tolist())
        assert rows.shape[0] == sum(counts)
        units.extend(rows.split(counts))
        if own_decode:
            placement = part[IMAGE_TOKEN_PLACEMENT_KEY].as_tensor()

    if own_decode:
        assert placement is not None and placement.shape[0] == len(full_units)
        units = [units[i] for i in placement[:, 0].argsort().tolist()]
    assert len(units) == len(full_units)
    for got, want in zip(units, full_units, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)


def test_t1_encoder_rejects_the_t2_payload_rows(nm4, monkeypatch) -> None:
    """A T=1 encoder emits one grid per frame, so the T=2 counts reject its rows."""
    encoder = _build_encoder(nm4, monkeypatch, temporal=1)
    assert not hasattr(encoder, "video_patch_embed")
    with pytest.raises(RuntimeError, match="media embedding rows"):
        _encode(encoder, _full_batch())
