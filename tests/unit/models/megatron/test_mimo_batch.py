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

"""MiMo role batches match the pinned Core model and native Pixtral APIs."""

from types import SimpleNamespace

import pytest
import torch

# Collection happens before pytest applies the mcore marker filter.
pytest.importorskip("megatron.bridge")

from nemo_rl.data.energon.mimo_image_split import (
    assign_images_to_encoder_ranks,
    image_token_placement,
)
from nemo_rl.data.multimodal_utils import (
    IMAGE_TOKEN_PLACEMENT_KEY,
    MIMO_MEDIA_OUTPUT_COUNTS_KEY,
    PackedTensor,
    attach_media_token_validity_mask,
)
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.models.megatron.train import (
    _mimo_encoder_batch,
    _mimo_language_batch,
    mimo_media_placeholder_token_id,
)

pytestmark = pytest.mark.mcore


def test_mimo_language_batch_preserves_packed_positions_and_boundaries():
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6]])
    positions = torch.tensor([[0, 1, 2, 0, 1, 2]])
    boundaries = torch.tensor([0, 3, 6], dtype=torch.int32)
    microbatch = SimpleNamespace(
        input_ids=tokens,
        position_ids=positions,
        packed_seq_params=SimpleNamespace(
            cu_seqlens_q=boundaries, cu_seqlens_q_padded=boundaries, max_seqlen_q=3
        ),
        data_dict={
            "token_mask": torch.tensor([[0, 0, 1, 0, 0, 1]]),
            "sample_mask": torch.ones(1),
        },
    )
    batch = _mimo_language_batch(microbatch, SimpleNamespace(special_token_ids={}))
    assert batch["position_ids"] is positions
    torch.testing.assert_close(batch["cu_seqlens"], boundaries.unsqueeze(0))
    torch.testing.assert_close(batch["cu_seqlens_padded"], boundaries.unsqueeze(0))
    assert batch["max_seqlen"] == 3
    assert isinstance(batch["max_seqlen"], torch.Tensor)
    assert batch["max_seqlen"].dtype == torch.int32
    assert "packing_kwargs" not in batch
    assert batch["labels"].tolist() == [[-100, 3, -100, -100, 6, -100]]
    assert batch["loss_mask"].tolist() == [[0, 1, 0, 0, 1, 0]]


def _language_microbatch(
    input_ids: torch.Tensor,
    placement: torch.Tensor | None,
    validity: torch.Tensor | None = None,
) -> SimpleNamespace:
    data = {
        "token_mask": torch.ones_like(input_ids),
        "sample_mask": torch.ones(input_ids.shape[0]),
    }
    if placement is not None:
        data[IMAGE_TOKEN_PLACEMENT_KEY] = PackedTensor([placement], dim_to_pack=0)
    if validity is not None:
        data["media_token_validity_mask"] = validity
    return SimpleNamespace(
        input_ids=input_ids,
        position_ids=None,
        packed_seq_params=None,
        data_dict=BatchedDataDict(data),
    )


@pytest.mark.parametrize(
    ("ranks", "image_costs"),
    [(1, [30, 10, 40, 20]), (2, [30, 10, 40, 20]), (3, [10, 40, 30, 20])],
)
def test_image_token_placement_puts_every_encoder_row_at_its_image_token(
    ranks, image_costs
):
    from megatron.core.models.mimo.model.base import MimoModel

    # Images of 3, 1, 4 and 2 rows between text tokens; image token 9.
    rows = [3, 1, 4, 2]
    input_ids = torch.tensor([[1, *[9] * 3, 2, 9, *[9] * 4, 3, 4, *[9] * 2, 5]])
    images_per_rank = assign_images_to_encoder_ranks(image_costs, ranks)
    rank_order = [image for images in images_per_rank for image in images]
    assert (rank_order == sorted(rank_order)) == (ranks == 1)
    model = SimpleNamespace(special_token_ids={"images": 9})
    placement = image_token_placement(rows, images_per_rank)
    indices = _mimo_language_batch(_language_microbatch(input_ids, placement), model)[
        "modality_token_indices"
    ]

    # The encoder ranks send their images' rows in rank order.
    starts = [sum(rows[:image]) for image in range(len(rows))]
    slots = [starts[i] + row for i in rank_order for row in range(rows[i])]
    image_tokens = (input_ids.reshape(-1) == 9).nonzero().squeeze(1)
    assert indices["images"].tolist() == image_tokens[slots].tolist()
    embeddings = {"images": torch.empty(sum(rows), 1)}
    MimoModel._validate_precomputed_token_indices(
        embeddings, indices, input_ids.numel()
    )
    if ranks == 1:
        # One encoder rank sends its images in media order: Core's own mapping.
        core = MimoModel._token_indices_from_special_ids(model, input_ids, embeddings)
        assert indices.keys() == core.keys()
        for key, value in core.items():
            assert torch.equal(indices[key], value), key


def test_image_token_placement_without_images_or_with_a_wrong_row_count():
    model = SimpleNamespace(special_token_ids={"images": 9})
    text = torch.tensor([[1, 2, 3]])
    assert "modality_token_indices" not in _mimo_language_batch(
        _language_microbatch(text, None), model
    )
    empty = image_token_placement([], [[], []])
    indices = _mimo_language_batch(_language_microbatch(text, empty), model)[
        "modality_token_indices"
    ]
    assert indices["text"].tolist() == [0, 1, 2]
    assert indices["images"].tolist() == []
    # On the host the check fails at once; on the GPU it fails at a later sync.
    with pytest.raises(RuntimeError, match="one row per image token"):
        _mimo_language_batch(
            _language_microbatch(torch.tensor([[1, 9, 9]]), torch.tensor([[0, 1]])),
            model,
        )


def test_mimo_media_placeholder_token_id_comes_from_the_models_one_modality(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from megatron.bridge.training import megatron_mimo_parallel_utils

    # Every MIMO role wraps the same model, so the unwrap is what makes the id
    # the same on an encoder rank as on a language one.
    monkeypatch.setattr(
        megatron_mimo_parallel_utils,
        "unwrap_megatron_mimo_model",
        lambda model: model.inner,
    )
    inner = SimpleNamespace(special_token_ids={"images": 18})
    assert mimo_media_placeholder_token_id(SimpleNamespace(inner=inner)) == 18

    # The validity mask marks one id per position, so a second modality would
    # need the caller to say which one it means.
    inner.special_token_ids = {"images": 18, "audio": 19}
    with pytest.raises(ValueError, match="exactly one modality placeholder"):
        mimo_media_placeholder_token_id(SimpleNamespace(inner=inner))


def test_mimo_language_batch_reads_a_placeholder_id_without_media_as_text():
    # The policy sampled the image placeholder, or the prompt quoted it, in a
    # row that carries no image. vLLM embedded it as text, so the trainer has
    # to read it as text: as an anchor MimoModel would want an embedding for it
    # and refuse the batch for having one more image token than image.
    model = SimpleNamespace(special_token_ids={"images": 9})
    input_ids = torch.tensor([[1, 9, 3]])
    batch = _mimo_language_batch(
        _language_microbatch(input_ids, None, torch.zeros(1, 3, dtype=torch.bool)),
        model,
    )

    indices = batch["modality_token_indices"]
    assert indices["text"].tolist() == [0, 1, 2]
    assert indices["images"].tolist() == []
    # Read as text, the placeholder id is a token the model is trained to
    # predict; as an anchor it would carry no loss at all.
    assert batch["labels"].tolist() == [[9, 3, -100]]
    assert batch["loss_mask"].tolist() == [[1, 1, 0]]


def test_mimo_language_batch_keeps_a_placeholder_id_with_media_as_an_anchor():
    model = SimpleNamespace(special_token_ids={"images": 9})
    input_ids = torch.tensor([[1, 9, 3]])
    batch = _mimo_language_batch(
        _language_microbatch(input_ids, None, torch.tensor([[False, True, False]])),
        model,
    )

    indices = batch["modality_token_indices"]
    assert indices["images"].tolist() == [1]
    assert indices["text"].tolist() == [0, 2]
    assert batch["labels"].tolist() == [[-100, 3, -100]]
    assert batch["loss_mask"].tolist() == [[0, 1, 0]]


def test_mimo_language_batch_splits_placeholder_ids_row_by_row():
    # One row holds an image, the next holds the same id and no image. The
    # validity mask is what tells the two apart; the id alone cannot.
    model = SimpleNamespace(special_token_ids={"images": 9})
    input_ids = torch.tensor([[1, 9, 3], [9, 2, 3]])
    validity = torch.tensor([[False, True, False], [False, False, False]])

    indices = _mimo_language_batch(
        _language_microbatch(input_ids, None, validity), model
    )["modality_token_indices"]

    assert indices["images"].tolist() == [1]
    assert indices["text"].tolist() == [0, 2, 3, 4, 5]


def test_a_mixed_batch_keeps_its_validity_mask_through_the_microbatch_iterator():
    """A media row and a media-free row reach the model in one microbatch.

    The tests above hand ``_mimo_language_batch`` a microbatch already shaped
    the way the worker shapes it, which leaves the transport between the two
    untested. This runs it: the mask is attached to the whole batch, the
    microbatch iterator cuts it alongside ``input_ids``, and the language batch
    reads its anchors off whatever arrives. A mask dropped or misaligned in
    there does not raise, it moves the anchors onto the wrong tokens.
    """
    from nemo_rl.models.megatron.data import get_microbatch_iterator

    img, txt = 9, 1
    # Row 0 carries an image; row 1 merely spells its placeholder id. That is
    # the mixed text-and-media batch, on which GRPO writes the mask over both.
    input_ids = torch.tensor([[txt, img, txt], [img, txt, txt]])
    data = BatchedDataDict(
        {
            "input_ids": input_ids,
            "input_lengths": torch.tensor([3, 3]),
            "token_mask": torch.ones_like(input_ids),
            "sample_mask": torch.ones(2),
            "media_token_validity_mask": torch.tensor(
                [[False, True, False], [False, False, False]]
            ),
        }
    )
    attach_media_token_validity_mask(data, img)
    cfg = {
        "dynamic_batching": {"enabled": False},
        "sequence_packing": {"enabled": False},
        "make_sequence_length_divisible_by": 1,
        "megatron_cfg": {
            "tensor_model_parallel_size": 1,
            "pipeline_model_parallel_size": 1,
            "context_parallel_size": 1,
            "sequence_parallel": False,
        },
    }
    iterator, num_microbatches, *_ = get_microbatch_iterator(
        data, cfg, mbs=2, straggler_timer=None
    )
    assert num_microbatches == 1

    batch = _mimo_language_batch(
        next(iterator), SimpleNamespace(special_token_ids={"images": img})
    )

    # Only row 0's placeholder anchors an image. Every other position of the
    # flattened batch is text, row 1's placeholder id included.
    indices = batch["modality_token_indices"]
    assert indices["images"].tolist() == [1]
    assert indices["text"].tolist() == [0, 2, 3, 4, 5]


def test_mimo_language_batch_rejects_a_validity_mask_off_its_rows():
    model = SimpleNamespace(special_token_ids={"images": 9})
    with pytest.raises(ValueError, match="media-token validity mask"):
        _mimo_language_batch(
            _language_microbatch(
                torch.tensor([[1, 9, 3]]), None, torch.ones(1, 2, dtype=torch.bool)
            ),
            model,
        )


def test_mimo_language_batch_packs_media_anchors_onto_their_packed_positions():
    # Runtime packing leaves the masks on the rows they came from, so the
    # anchors are found there and packed afterwards. The padded sequence is
    # shorter than the row it came from, so an anchor's packed position is not
    # its position in the unpacked rows: the second row's placeholder sits at
    # flat index 6 unpacked and at 5 packed.
    model = SimpleNamespace(special_token_ids={"images": 9})
    rows = torch.tensor([[1, 9, 3, 0], [4, 5, 9, 7]])
    padded = torch.tensor([0, 3, 7], dtype=torch.int32)
    microbatch = SimpleNamespace(
        input_ids=torch.tensor([[1, 9, 3, 4, 5, 9, 7]]),
        position_ids=None,
        packed_seq_params=SimpleNamespace(
            cu_seqlens_q=padded, cu_seqlens_q_padded=padded, max_seqlen_q=4
        ),
        data_dict=BatchedDataDict(
            {
                "input_ids": rows,
                "input_lengths": torch.tensor([3, 4]),
                "token_mask": torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]]),
                "sample_mask": torch.ones(2),
                "media_token_validity_mask": rows == 9,
            }
        ),
    )

    batch = _mimo_language_batch(microbatch, model)
    assert batch["modality_token_indices"]["images"].tolist() == [1, 5]
    assert batch["loss_mask"].tolist() == [[0, 1, 0, 1, 0, 1, 0]]


def test_mimo_language_batch_packs_masks_left_on_their_rows():
    # Runtime packing packs the tokens at microbatch time and leaves the masks
    # on the rows they came from, so they reach here in the unpacked layout.
    rows = torch.tensor([[1, 2, 3, 0], [4, 5, 6, 7]])
    packed = torch.tensor([[1, 2, 3, 0, 4, 5, 6, 7]])
    # Every PackedSeqParams boundary is a padded one; the three-token first
    # sequence is padded to four before the second one starts.
    padded = torch.tensor([0, 4, 8], dtype=torch.int32)
    microbatch = SimpleNamespace(
        input_ids=packed,
        position_ids=None,
        packed_seq_params=SimpleNamespace(
            cu_seqlens_q=padded, cu_seqlens_q_padded=padded, max_seqlen_q=4
        ),
        data_dict={
            "input_ids": rows,
            "input_lengths": torch.tensor([3, 4]),
            "token_mask": torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]]),
            "sample_mask": torch.ones(2),
        },
    )
    batch = _mimo_language_batch(microbatch, SimpleNamespace(special_token_ids={}))
    assert batch["loss_mask"].shape == packed.shape
    # Each sequence predicts only its own tokens: position 2 is the last of the
    # first sequence and must not be asked to predict the second sequence's 4.
    assert batch["loss_mask"].tolist() == [[1, 1, 0, 0, 1, 1, 1, 0]]
    assert batch["labels"].tolist() == [[2, 3, -100, -100, 5, 6, 7, -100]]


def test_mimo_language_batch_rejects_masks_that_fit_no_layout():
    boundaries = torch.tensor([0, 4], dtype=torch.int32)
    microbatch = SimpleNamespace(
        input_ids=torch.tensor([[1, 2, 3, 4]]),
        position_ids=None,
        packed_seq_params=SimpleNamespace(
            cu_seqlens_q=boundaries, cu_seqlens_q_padded=boundaries, max_seqlen_q=4
        ),
        data_dict={
            "input_ids": torch.tensor([[1, 2, 3]]),
            "input_lengths": torch.tensor([3]),
            "token_mask": torch.tensor([[1, 1]]),
            "sample_mask": torch.ones(1),
        },
    )
    with pytest.raises(ValueError, match="do not match the input batch rows"):
        _mimo_language_batch(microbatch, SimpleNamespace(special_token_ids={}))


def test_mimo_language_batch_withholds_labels_for_logits():
    tokens = torch.tensor([[1, 2, 3]])
    microbatch = SimpleNamespace(
        input_ids=tokens,
        position_ids=torch.tensor([[0, 1, 2]]),
        packed_seq_params=None,
        data_dict={
            "token_mask": torch.tensor([[1, 1, 1]]),
            "sample_mask": torch.ones(1),
        },
    )
    batch = _mimo_language_batch(
        microbatch, SimpleNamespace(special_token_ids={}), with_labels=False
    )
    # Labels make the language model return per-token losses; every NeMo-RL
    # post-processor consumes the logits it returns without them.
    assert batch["labels"] is None
    assert batch["loss_mask"].tolist() == [[1, 1, 1]]


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("mtp_layers", [1, 2])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_mimo_mtp_gradients_match_with_explicit_and_derived_labels(
    monkeypatch: pytest.MonkeyPatch, packed: bool, mtp_layers: int, device: str
) -> None:
    """Use Core's actual MTP backward to check prompt/media and pack masks."""
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.pipeline_parallel.schedules import forward_step_calc_loss
    from megatron.core.transformer.multi_token_prediction import (
        MTPLossAutoScaler,
        process_mtp_loss,
    )

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    tokens = torch.tensor(
        [[1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8]], device=device
    )
    boundaries = torch.tensor([0, 8, 16], dtype=torch.int32, device=device)
    packing = (
        PackedSeqParams(
            cu_seqlens_q=boundaries,
            cu_seqlens_kv=boundaries,
            cu_seqlens_q_padded=boundaries,
            cu_seqlens_kv_padded=boundaries,
            max_seqlen_q=8,
            max_seqlen_kv=8,
            qkv_format="thd",
        )
        if packed
        else None
    )
    microbatch = SimpleNamespace(
        input_ids=tokens,
        position_ids=torch.arange(16, device=device).unsqueeze(0),
        packed_seq_params=packing,
        data_dict={
            "input_ids": tokens,
            "token_mask": torch.tensor([[0, 0, 0, 0, 1, 0, 1, 1] * 2], device=device),
            "sample_mask": torch.ones(1, device=device),
        },
    )
    config = SimpleNamespace(
        mtp_num_layers=mtp_layers,
        mtp_detach_heads=False,
        mtp_loss_scaling_factor=0.1,
        mtp_ce_loss_weight=1.0,
        mtp_kl_loss_weight=0.0,
        calculate_per_token_loss=True,
        mtp_normalize_loss_by_main_tokens=True,
        grad_scale_func=None,
        timers=None,
    )
    monkeypatch.setattr(
        MTPLossAutoScaler, "main_loss_backward_scale", torch.tensor(1.0, device=device)
    )
    from nemo_rl.algorithms.loss.loss_functions import NLLLossFn
    from nemo_rl.models.megatron import train

    monkeypatch.setattr(train, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(train, "get_tensor_model_parallel_group", lambda: None)
    monkeypatch.setattr(train, "get_context_parallel_group", lambda: None)
    monkeypatch.setattr(train, "get_context_parallel_world_size", lambda: 1)
    grads = []
    for with_labels in (True, False):
        batch = _mimo_language_batch(
            microbatch,
            SimpleNamespace(special_token_ids={"images": 6}),
            with_labels=with_labels,
        )
        hidden = torch.zeros(
            16 * (mtp_layers + 1), 1, 16, requires_grad=True, device=device
        )

        def output_layer(value: torch.Tensor, **kwargs):
            return value, None

        def cross_entropy(labels: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.cross_entropy(
                logits.transpose(0, 1).reshape(-1, 16),
                labels.reshape(-1),
                reduction="none",
            ).view_as(labels)

        result = process_mtp_loss(
            hidden_states=hidden,
            labels=batch["labels"],
            loss_mask=batch["loss_mask"],
            output_layer=output_layer,
            output_weight=None,
            is_training=False,
            compute_language_model_loss=cross_entropy,
            config=config,
            input_ids=tokens,
            packed_seq_params=packing,
        )
        if with_labels:
            num_tokens = batch["loss_mask"].sum()
        config.mtp_grad_scale_func = None

        def collect(output: torch.Tensor):
            return output.sum() * 0, num_tokens, {}

        if not with_labels:
            # Exercise the actual three-value post-processor, with a zero main
            # gradient so only Core's auxiliary gradients are compared here.
            def prepare(logits, data, **kwargs):
                return {"next_token_logprobs": (logits.sum() * 0).expand(1, 15)}, data

            collect = train.LossPostProcessor(
                loss_fn=NLLLossFn(),
                cfg={"sequence_packing": {"enabled": False}},
                prepare_fn=prepare,
            )(
                microbatch.data_dict,
                global_valid_seqs=torch.tensor(1.0, device=device),
                global_valid_toks=num_tokens,
                num_tokens=num_tokens,
            )

        loss, schedule_tokens = forward_step_calc_loss(
            model=SimpleNamespace(),
            output_tensor=result,
            loss_func=collect,
            config=config,
            vp_stage=None,
            collect_non_loss_data=False,
            num_microbatches=1,
            forward_data_store=[],
            cp_group_size=1,
            is_last_stage=True,
        )
        loss.backward()
        assert hidden.grad is not None
        # Both collectors now give the finalizer the real token count;
        # neither installs an MTP-specific normalization hook.
        torch.testing.assert_close(schedule_tokens, num_tokens)
        grads.append(hidden.grad / schedule_tokens.clamp(min=1))
    assert grads[0].abs().sum() > 0
    torch.testing.assert_close(grads[0], grads[1])


def test_mimo_pixtral_batch_sends_x_and_no_input_ids() -> None:
    pixels = torch.ones(4, 588, dtype=torch.bfloat16)
    microbatch = SimpleNamespace(
        input_ids=torch.tensor([[1, 99, 99, 99, 99, 2]]),
        data_dict=BatchedDataDict(
            {
                "pixel_values": PackedTensor([pixels], dim_to_pack=0),
                "imgs_sizes": PackedTensor([torch.tensor([[28, 28]])], dim_to_pack=0),
            }
        ),
    )
    model = SimpleNamespace(
        modality_submodules={
            "images": SimpleNamespace(
                encoders={"pixtral": SimpleNamespace(patch_dim=14)}
            )
        }
    )
    batch = _mimo_encoder_batch(microbatch, model)
    # Encoder ranks send no input_ids: the pack's image placeholders can also
    # cover media of other encoder ranks of the lane.
    assert batch["input_ids"] is None
    payload = batch["modality_inputs"]["images"]["pixtral"]
    torch.testing.assert_close(payload["x"], pixels.unsqueeze(0))
    assert set(payload) == {"x", "imgs_sizes", "packed_seq_params"}
    assert payload["imgs_sizes"].device.type == "cpu"
    assert payload["packed_seq_params"].cu_seqlens_q.tolist() == [0, 4]
    assert payload["packed_seq_params"].max_seqlen_q == 4
    microbatch.data_dict["imgs_sizes"] = PackedTensor(
        [torch.tensor([[14, 28]])], dim_to_pack=0
    )
    with pytest.raises(ValueError, match="disagree with imgs_sizes"):
        _mimo_encoder_batch(microbatch, model)


def test_mimo_encoder_batch_passes_frames_and_output_counts() -> None:
    model = SimpleNamespace(
        modality_submodules={
            "images": SimpleNamespace(
                encoders={"pixtral": SimpleNamespace(patch_dim=14)}
            )
        }
    )
    # One image followed by a two-frame video; temporal patch size is one.
    pixels = torch.arange(12 * 588, dtype=torch.float32).reshape(12, 588)
    data = BatchedDataDict(
        {
            "pixel_values": PackedTensor([pixels], dim_to_pack=0),
            "imgs_sizes": PackedTensor(
                [torch.tensor([[28, 28], [28, 28], [28, 28]])], dim_to_pack=0
            ),
            "num_frames": PackedTensor([torch.tensor([1, 2])], dim_to_pack=0),
            MIMO_MEDIA_OUTPUT_COUNTS_KEY: PackedTensor(
                [torch.tensor([4, 4, 4])], dim_to_pack=0
            ),
        }
    )
    microbatch = SimpleNamespace(
        input_ids=torch.ones(1, 16, dtype=torch.long), data_dict=data
    )
    payload = _mimo_encoder_batch(microbatch, model)["modality_inputs"]["images"][
        "pixtral"
    ]
    assert set(payload) == {
        "x",
        "imgs_sizes",
        "packed_seq_params",
        "num_frames",
        "expected_output_counts",
    }
    torch.testing.assert_close(payload["x"], pixels.unsqueeze(0))
    assert payload["num_frames"].tolist() == [1, 2]
    assert payload["num_frames"].dtype == torch.int32
    assert payload["expected_output_counts"].tolist() == [4, 4, 4]
    assert payload["expected_output_counts"].dtype == torch.int32
    assert payload["expected_output_counts"].device.type == "cpu"
    assert payload["packed_seq_params"].cu_seqlens_q.tolist() == [0, 4, 8, 12]

    # Without output counts the payload has no expected_output_counts.
    del data[MIMO_MEDIA_OUTPUT_COUNTS_KEY]
    payload = _mimo_encoder_batch(microbatch, model)["modality_inputs"]["images"][
        "pixtral"
    ]
    assert "expected_output_counts" not in payload


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_mimo_pixtral_keeps_geometry_on_cpu_and_attention_boundaries_on_cuda():
    data = BatchedDataDict(
        {
            "input_ids": torch.tensor([[1, 99, 99, 99, 99, 2]]),
            "pixel_values": PackedTensor([torch.ones(4, 588)], dim_to_pack=0),
            "imgs_sizes": PackedTensor([torch.tensor([[28, 28]])], dim_to_pack=0),
        }
    ).to("cuda")
    assert data["imgs_sizes"].as_tensor().device.type == "cpu"
    model = SimpleNamespace(
        modality_submodules={
            "images": SimpleNamespace(
                encoders={"pixtral": SimpleNamespace(patch_dim=14)}
            )
        }
    )
    payload = _mimo_encoder_batch(
        SimpleNamespace(input_ids=data["input_ids"], data_dict=data), model
    )["modality_inputs"]["images"]["pixtral"]
    assert payload["x"].device.type == "cuda"
    assert payload["imgs_sizes"].device.type == "cpu"
    assert payload["packed_seq_params"].cu_seqlens_q.device.type == "cuda"
    assert payload["packed_seq_params"].cu_seqlens_q.tolist() == [0, 4]
