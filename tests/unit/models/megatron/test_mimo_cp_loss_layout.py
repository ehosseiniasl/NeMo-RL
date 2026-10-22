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

"""Check MIMO's real CP routing against independent full-sequence targets.

The decoder and vocabulary projection are identity functions over known logits.
Partitioning, decoder layout transitions, HybridModel.forward, MTP preparation
and loss attachment, MIMO's language call, and NeMo-RL logprob collection are real.
This isolates token ordering from checkpoint quality and optimizer updates.
"""

from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist


def _check_mimo_layout(rank: int, world_size: int, *, mtp_layers: int) -> None:
    from megatron.core.context_parallel.layout import ContextParallelLayoutManager
    from megatron.core.models.hybrid.hybrid_model import HybridModel
    from megatron.core.models.mimo.model.base import MimoModel
    from megatron.core.models.mimo.partition.utils import (
        PartitionAdapter,
        PartitionConfig,
    )
    from megatron.core.transformer.multi_token_prediction import (
        MTPLossAutoScaler,
        MultiTokenPredictionBlock,
    )

    from nemo_rl.algorithms.loss import prepare_packed_loss_input
    from nemo_rl.algorithms.loss.loss_functions import NLLLossFn
    from nemo_rl.distributed.batched_data_dict import BatchedDataDict
    from nemo_rl.distributed.model_utils import (
        from_parallel_logits_to_logprobs_packed_sequences,
    )

    tp_group = None
    for peer in range(world_size):
        group = dist.new_group([peer])
        if peer == rank:
            tp_group = group
    bounds = (0, 128, 320, 512)
    logical_bounds = torch.tensor([0, 117, 291, 462], device="cuda", dtype=torch.int32)
    padded_bounds = torch.tensor(bounds, device="cuda", dtype=torch.int32)
    tokens = (torch.arange(512, device="cuda") % 127 + 1).unsqueeze(0)
    mask = torch.ones_like(tokens, dtype=torch.float32)
    for i, start in enumerate(bounds[:-1]):
        length = int(logical_bounds[i + 1] - logical_bounds[i])
        tokens[:, start + length : bounds[i + 1]] = 0
        mask[:, start + length : bounds[i + 1]] = 0
        mask[:, start] = 0
    mask[:, 13::7] = 0
    labels = tokens.roll(-1, 1)
    # Distinct next-token peaks make a wrong CP layout produce a large loss.
    full_logits = torch.zeros(1, 512, 128, device="cuda")
    full_logits.scatter_(-1, labels.unsqueeze(-1), 7.0)
    full_logits.requires_grad_()
    reference_logprobs = (
        full_logits.log_softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)[:, :-1]
    )
    denominator = mask[:, 1:].sum()
    reference_loss = -(reference_logprobs * mask[:, 1:]).sum() / denominator
    reference_loss.backward()

    adapter = PartitionAdapter(
        PartitionConfig(
            seq_parallel=False,
            use_cp=True,
            tp_comm_overlap=False,
            max_seq_len=512,
            kv_format="thd",
            linear_cp_layout="contiguous",
            attention_cp_layout="zigzag",
            cp_group=dist.group.WORLD,
            tp_group=tp_group,
            tp_cp_group=dist.group.WORLD,
        )
    )
    cp_batch = adapter.partition(
        embeddings=full_logits.detach().transpose(0, 1).requires_grad_(),
        input_ids=tokens,
        position_ids=torch.arange(512, device="cuda").unsqueeze(0),
        labels=None,
        loss_mask=mask,
        mtp_input_mask=None,
        cu_seqlens=logical_bounds.unsqueeze(0),
        cu_seqlens_padded=padded_bounds.unsqueeze(0),
        max_seqlen=torch.tensor([192], dtype=torch.int32, device="cuda"),
    )
    manager = ContextParallelLayoutManager(
        layer_layouts=("zigzag",),
        boundary_layout="contiguous",
        sequence_parallel=False,
        cp_group=dist.group.WORLD,
        tp_group=tp_group,
        tp_cp_group=dist.group.WORLD,
    )

    def decoder(hidden_states, cp_layout_plan, **kwargs):
        attention = manager.prepare_layer_input(0, hidden_states, cp_layout_plan)
        return manager.finalize_layer_output(0, attention, cp_layout_plan)

    config = SimpleNamespace(
        fine_grained_activation_offloading=False,
        moe_paged_stash=False,
        mtp_num_layers=mtp_layers,
        mtp_detach_heads=False,
        # Isolate the main gradient; separate tests check nonzero MTP gradients.
        mtp_loss_scaling_factor=0.0,
        calculate_per_token_loss=True,
        mtp_normalize_loss_by_main_tokens=True,
        grad_scale_func=None,
        mtp_grad_scale_func=None,
        use_mup=False,
        linear_cp_layout="contiguous",
        attention_cp_layout="zigzag",
    )

    class MTP:
        prepare_cp_layout = MultiTokenPredictionBlock.prepare_cp_layout

        def __init__(self):
            self.config = config
            self.cp_group = dist.group.WORLD
            self.sequence_parallel = False
            self.tp_group = tp_group
            self.tp_cp_group = dist.group.WORLD

        def __call__(self, hidden_states, **kwargs):
            torch.testing.assert_close(
                kwargs["input_ids"], cp_batch.get_batch("zigzag")["tokens"]
            )
            return torch.cat([hidden_states] * (1 + mtp_layers), dim=0)

    def cross_entropy(targets, logits):
        return torch.nn.functional.cross_entropy(
            logits.transpose(0, 1).reshape(-1, 128),
            targets.reshape(-1),
            reduction="none",
        ).view_as(targets)

    model = SimpleNamespace(
        config=config,
        pre_process=False,
        post_process=True,
        position_embedding_type="none",
        decoder=decoder,
        share_embeddings_and_output_weights=False,
        mtp_process=bool(mtp_layers),
        mtp=MTP(),
        embedding=None,
        training=False,
        output_layer=lambda x, **kwargs: (x, None),
        _scale_logits=lambda x: x,
        compute_language_model_loss=cross_entropy,
        pg_collection=SimpleNamespace(cp=dist.group.WORLD, dp_cp=dist.group.WORLD),
        tp_group=tp_group,
    )
    MTPLossAutoScaler.main_loss_backward_scale = torch.tensor(1.0, device="cuda")
    local_hidden = cp_batch.get_batch()["decoder_input"]
    local_hidden.retain_grad()
    output = MimoModel._forward_prepared_language_inputs(
        SimpleNamespace(language_model=partial(HybridModel.forward, model)),
        cp_batch,
        attention_mask=None,
    )
    expected_logits = full_logits.detach().chunk(world_size, 1)[rank]
    torch.testing.assert_close(output, expected_logits)

    def logprobs(layout):
        return from_parallel_logits_to_logprobs_packed_sequences(
            output,
            tokens,
            bounds,
            512,
            0,
            128,
            tp_group,
            cp_group=dist.group.WORLD,
            chunk_size=32,
            return_packed_layout=True,
            cp_layout=layout,
        )

    actual = logprobs("contiguous")
    # Per-sequence wrap targets differ only at masked pack boundaries.
    torch.testing.assert_close(
        actual * mask[:, 1:],
        reference_logprobs.detach() * mask[:, 1:],
        atol=1e-5,
        rtol=1e-5,
    )
    wrong = -(logprobs("zigzag") * mask[:, 1:]).sum() / denominator
    assert wrong > reference_loss + 2.0, "The control must detect wrong target pairing"
    data = BatchedDataDict(
        {
            "input_ids": tokens,
            "token_mask": mask,
            "sample_mask": torch.ones(1, device="cuda"),
            "cu_seqlens": logical_bounds.unsqueeze(0),
        }
    )
    loss_fn = NLLLossFn()
    inputs, prepared = prepare_packed_loss_input(
        output,
        data,
        loss_fn,
        tuple(logical_bounds.tolist()),
        bounds,
        vocab_parallel_rank=0,
        vocab_parallel_group=tp_group,
        context_parallel_group=dist.group.WORLD,
        chunk_size=32,
        cp_layout="contiguous",
    )
    loss, _ = loss_fn(
        **inputs,
        data=prepared,
        global_valid_seqs=None,
        global_valid_toks=denominator,
    )
    (loss / world_size).backward()
    torch.testing.assert_close(loss, reference_loss, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        local_hidden.grad.transpose(0, 1),
        full_logits.grad.chunk(world_size, 1)[rank],
        atol=1e-6,
        rtol=1e-5,
    )
    if rank == 0:
        print(
            {
                "cp": world_size,
                "mtp": mtp_layers,
                "loss": float(loss),
                "reference_loss": float(reference_loss),
                "wrong_layout_loss": float(wrong),
            }
        )


@pytest.mark.mcore
@pytest.mark.parametrize("mtp_layers", [0, 2])
def test_mimo_contiguous_outputs_and_loss(distributed_test_runner, mtp_layers):
    distributed_test_runner(
        partial(_check_mimo_layout, mtp_layers=mtp_layers), world_size=4
    )
