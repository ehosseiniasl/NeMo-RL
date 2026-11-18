# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Regression coverage for MIMO parameter staging and gathering around optimizer steps."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

pytestmark = pytest.mark.mcore


@pytest.mark.parametrize("overlap_param_gather", [False, True])
@pytest.mark.parametrize("reuse_grad_buffer", [False, True])
def test_mimo_begin_stages_shared_params_before_step_initialization(
    monkeypatch: pytest.MonkeyPatch,
    overlap_param_gather: bool,
    reuse_grad_buffer: bool,
) -> None:
    # These imports require the optional Megatron/TE worker environment.
    from megatron.bridge.training import megatron_mimo_parallel_utils

    from nemo_rl.algorithms.loss.loss_functions import NLLLossFn
    from nemo_rl.models.policy.workers.megatron_policy_worker import (
        MegatronPolicyWorkerImpl,
    )

    worker = object.__new__(MegatronPolicyWorkerImpl)
    worker.model = (
        torch.nn.Module()
    )  # MIMO wraps its children, not this module, in DDP.
    worker.model.eval()
    worker.mimo_runtime = SimpleNamespace(module_to_grid_tuple=[(worker.model, None)])
    worker.megatron_cfg = SimpleNamespace(
        optimizer=SimpleNamespace(reuse_grad_buf_for_mxfp8_param_ag=reuse_grad_buffer),
        ddp=SimpleNamespace(overlap_param_gather=overlap_param_gather),
    )
    worker._train_step_state = None
    masters = torch.tensor([1.0, 2.0, 3.0, 4.0])
    shared_buffer = masters.clone()
    events: list[str] = []
    should_stage = overlap_param_gather and reuse_grad_buffer
    loss_fn = NLLLossFn()

    def clear_buffers(module_to_grid_tuple: list[tuple[object, object]]) -> None:
        assert module_to_grid_tuple is worker.mimo_runtime.module_to_grid_tuple
        shared_buffer.zero_()
        events.append("clear_buffers")

    def clear_optimizer_grads() -> None:
        events.append("clear_optimizer_grads")

    def stage_params() -> None:
        assert events == ["clear_buffers", "clear_optimizer_grads"]
        assert torch.count_nonzero(shared_buffer).item() == 0
        shared_buffer.copy_(masters)
        events.append("stage_params")

    def initialize_step(**kwargs: object) -> dict[str, object]:
        assert kwargs == {"loss_fn": loss_fn, "gbs": 4, "mbs": 1}
        expected = masters if should_stage else torch.zeros_like(masters)
        torch.testing.assert_close(shared_buffer, expected, rtol=0, atol=0)
        events.append("initialize_step")
        return {}

    worker.optimizer = SimpleNamespace(
        zero_grad=Mock(side_effect=clear_optimizer_grads),
        prepare_model_params_for_param_sync=Mock(side_effect=stage_params),
    )
    worker._split_step_state_init = Mock(side_effect=initialize_step)
    monkeypatch.setattr(
        megatron_mimo_parallel_utils, "zero_grad_buffer_for_multimodule", clear_buffers
    )

    worker.begin_train_step(loss_fn, gbs=4, mbs=1)

    expected_events = ["clear_buffers", "clear_optimizer_grads"]
    if should_stage:
        expected_events.append("stage_params")
        worker.optimizer.prepare_model_params_for_param_sync.assert_called_once_with()
    else:
        worker.optimizer.prepare_model_params_for_param_sync.assert_not_called()
    assert events == [*expected_events, "initialize_step"]
    assert worker.model.training
    assert worker._train_step_state == {
        "mimo": True,
        "mimo_losses_reduced": [],
        "mimo_streaming": False,
    }


class _OverlappedDDP:
    """A DDP component whose optimizer step left this rank's copy of a shard stale.

    ``start_param_sync(force_sync=True)`` publishes the owner's updated values,
    as the deferred ``overlap_param_gather`` all-gather does.
    """

    def __init__(self, overlap_param_gather: bool, events: list[str], name: str):
        self.ddp_config = SimpleNamespace(
            overlap_param_gather=overlap_param_gather, use_distributed_optimizer=True
        )
        self.buffers = []
        self.expert_parallel_buffers = []
        self.weight = torch.tensor([1.0, 2.0])
        self.updated = torch.tensor([1.5, 2.5])
        self.events = events
        self.name = name
        if not overlap_param_gather:
            self.weight.copy_(self.updated)

    def start_param_sync(self, *, force_sync: bool) -> None:
        assert force_sync
        self.events.append(f"gather_{self.name}")
        for buffer in self.buffers:
            # Core's compact layer-wise gather receives into the gradient buffer.
            received = buffer.grad_data.view(torch.bfloat16)[: self.updated.numel()]
            received.copy_(self.updated)
            buffer.grad_data.zero_()
        self.weight.copy_(self.updated)


def _mimo_worker(monkeypatch: pytest.MonkeyPatch, *, mxfp8: bool):
    from nemo_rl.models.policy.workers.megatron_policy_worker import (
        MegatronPolicyWorkerImpl,
    )

    events: list[str] = []
    language = _OverlappedDDP(True, events, "language")
    # Bridge wraps encoders with overlap_param_gather off, so their optimizer
    # step already gathered synchronously.
    encoder = _OverlappedDDP(False, events, "encoder")
    worker = object.__new__(MegatronPolicyWorkerImpl)
    worker.model = torch.nn.Module()  # MIMO wraps its children, not this module.
    worker.mimo_runtime = SimpleNamespace(
        module_to_grid_tuple=[(language, None), (encoder, None)]
    )
    worker.megatron_cfg = SimpleNamespace(
        optimizer=SimpleNamespace(reuse_grad_buf_for_mxfp8_param_ag=mxfp8),
        ddp=SimpleNamespace(overlap_param_gather=True),
    )
    worker.optimizer = SimpleNamespace(
        prepare_model_params_for_param_sync=Mock(
            side_effect=lambda: events.append("stage_masters")
        )
    )

    worker.move_model = Mock(return_value=worker.model)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: events.append("synchronize"))
    return worker, language, encoder, events


@pytest.mark.parametrize("mxfp8", [False, True])
def test_mimo_refit_reads_params_after_the_pending_gather(
    monkeypatch: pytest.MonkeyPatch, mxfp8: bool
) -> None:
    worker, language, encoder, events = _mimo_worker(monkeypatch, mxfp8=mxfp8)
    worker.finalize_async_save = Mock(
        side_effect=lambda: events.append("finalize_async_save")
    )

    worker.sync_params_before_refit()

    worker.move_model.assert_not_called()
    torch.testing.assert_close(language.weight, language.updated, rtol=0, atol=0)
    staged = ["stage_masters"] if mxfp8 else []
    assert events == [
        "finalize_async_save",
        *staged,
        "gather_language",
        "synchronize",
    ]
    torch.testing.assert_close(encoder.weight, encoder.updated, rtol=0, atol=0)


@pytest.mark.parametrize("mxfp8", [False, True])
def test_mimo_sync_can_repeat_and_publish_another_update(
    monkeypatch: pytest.MonkeyPatch, mxfp8: bool
) -> None:
    worker, language, _, _ = _mimo_worker(monkeypatch, mxfp8=mxfp8)
    worker._sync_mimo_params()
    worker._sync_mimo_params()  # A checkpoint can follow refit at the same step.
    torch.testing.assert_close(language.weight, language.updated, rtol=0, atol=0)

    language.updated.add_(1)
    worker._sync_mimo_params()
    torch.testing.assert_close(language.weight, language.updated, rtol=0, atol=0)


def test_mimo_sync_does_not_stage_components_without_overlap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Encoders disable overlap even when the global language config enables it.
    worker, _, encoder, events = _mimo_worker(monkeypatch, mxfp8=True)
    worker.mimo_runtime.module_to_grid_tuple = [(encoder, None)]

    worker._sync_mimo_params()

    worker.optimizer.prepare_model_params_for_param_sync.assert_not_called()
    assert events == []
    torch.testing.assert_close(encoder.weight, encoder.updated, rtol=0, atol=0)


@pytest.mark.parametrize("mxfp8", [False, True])
def test_mimo_checkpoint_saves_params_after_the_pending_gather(
    monkeypatch: pytest.MonkeyPatch, mxfp8: bool
) -> None:
    worker, language, encoder, events = _mimo_worker(monkeypatch, mxfp8=mxfp8)
    worker.model.train()
    worker.scheduler = None
    worker.optimizer_cpu_offload = False
    worker.should_disable_forward_pre_hook = False
    worker.cfg = {"megatron_cfg": {}}
    worker._num_checkpoint_saves = 0
    worker.mcore_state = SimpleNamespace(
        cfg=SimpleNamespace(
            checkpoint=SimpleNamespace(save="original_path", async_save=False)
        )
    )
    worker.move_optimizer = lambda device: None
    worker._finalize_checkpoint_save = lambda **kwargs: None
    saved = []

    def save_state(*, optimizer: object, scheduler: object) -> None:
        events.append("save")
        saved.append(language.weight.clone())

    worker._save_checkpoint_state = save_state
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    worker.save_checkpoint(weights_path="ckpt/weights", optimizer_path="ckpt/optim")

    torch.testing.assert_close(saved[0], language.updated, rtol=0, atol=0)
    staged = ["stage_masters"] if mxfp8 else []
    expected = [*staged, "gather_language", "synchronize", "save"]
    assert events[-len(expected) :] == expected
    torch.testing.assert_close(encoder.weight, encoder.updated, rtol=0, atol=0)


def test_mimo_refit_skips_sync_without_overlap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker, _, _, events = _mimo_worker(monkeypatch, mxfp8=False)
    worker.megatron_cfg.ddp.overlap_param_gather = False
    worker.finalize_async_save = Mock(
        side_effect=lambda: events.append("finalize_async_save")
    )

    worker.sync_params_before_refit()

    assert events == []


def test_mimo_compact_layer_wise_gather_restores_released_grad_buffer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from megatron.core.distributed.param_and_grad_buffer import _ParamAndGradBuffer

    from nemo_rl.models.policy.workers import megatron_policy_worker

    worker, language, _, _ = _mimo_worker(monkeypatch, mxfp8=False)
    del worker.move_model  # Use the real buffer reload and release.
    monkeypatch.setattr(
        megatron_policy_worker, "DistributedDataParallel", _OverlappedDDP
    )
    buffer = object.__new__(_ParamAndGradBuffer)
    buffer.grad_data, buffer.param_data = torch.ones(4), None
    # offload_before_refit releases the gradient storage before the refit.
    buffer.offload_to_cpu(move_params=False, move_grads=True)
    language.ddp_config.use_distributed_optimizer = False
    language.buffers = [buffer]

    worker._sync_mimo_params()

    torch.testing.assert_close(language.weight, language.updated, rtol=0, atol=0)
    assert buffer.grad_data.untyped_storage().size() == 0
