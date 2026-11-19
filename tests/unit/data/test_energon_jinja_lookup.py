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

import multiprocessing
import threading
from collections.abc import Iterator
from copy import deepcopy
from typing import Any

import pytest
import torch
from transformers import PixtralProcessor
from transformers.utils import chat_template_utils

pytest.importorskip("megatron.energon")

from nemo_rl.data.energon.config import (
    EnergonConstructionSnapshotConfig,
    EnergonLoaderConfig,
    EnergonTaskEncoderConfig,
    EnergonTaskEncoderOptions,
)
from nemo_rl.data.energon.multimodal.cookers.generic import cook_conversation
from nemo_rl.data.energon.multimodal.task_encoders.generic_sft import (
    HFMultimodalSFTProcessorAdapter,
)
from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_multimodal import (
    Nemotron4MultiModalTaskEncoder,
)
from nemo_rl.data.energon.sft_dataloader import (
    EnergonSFTDataLoader,
    _identity_loader_config,
    _task_encoder,
)
from nemo_rl.data.energon.startup_optimizations import jinja_lookup
from tools.audit_n4_chat_template import example_cases

pytest_plugins = ("tests.unit.data.test_nm4_hf_processor_geometry",)

pytestmark = [pytest.mark.mcore, pytest.mark.usefixtures("energon_worker_context")]


@pytest.fixture(autouse=True)
def template_cache() -> Iterator[None]:
    chat_template_utils._compile_jinja_template.cache_clear()
    yield
    chat_template_utils._compile_jinja_template.cache_clear()


def _encoder(
    processor: PixtralProcessor, *, fast: bool, name: str = "nemotron4_multimodal"
) -> Nemotron4MultiModalTaskEncoder:
    return _task_encoder(
        loader_config=EnergonLoaderConfig(
            model_family="nemotron",
            task_encoder=EnergonTaskEncoderConfig(
                name=name,
                options={
                    "prompt_format": "processor_chat_template",
                    "temporal_patch_size": 1,
                    "patch_dim": 14,
                    "visual_geometry": "hf",
                    "fast_chat_template_lookup": fast,
                },
            ),
        ),
        adapter=HFMultimodalSFTProcessorAdapter(
            processor=processor,
            max_sequence_length=32768,
            add_bos=False,
            add_eos=False,
            add_generation_prompt=False,
        ),
        include_source_ids=True,
        max_sequence_length=32768,
        sequence_length_pad_multiple=1,
        tokenizer=processor.tokenizer,
        only_unmask_final=False,
    )


def _sample(payload: dict[str, Any]) -> Any:
    return cook_conversation(
        {
            "__key__": "lookup-test",
            "__restore_key__": ("lookup-test",),
            "__subflavors__": {},
            "__sources__": (),
            "json": deepcopy(payload),
        }
    )


def _environment(processor: PixtralProcessor) -> Any:
    return chat_template_utils._compile_jinja_template(
        processor.chat_template
    ).environment


@pytest.mark.parametrize("thinking", [False, True])
def test_native_preencode_preserves_tokens_loss_masks_and_source_keys(
    processor: PixtralProcessor, thinking: bool
) -> None:
    cases = example_cases(thinking)
    standard = _encoder(processor, fast=False)
    assert "getattr" not in vars(_environment(processor))
    samples = [
        _sample({**case["payload"], "enable_thinking": thinking}) for case in cases
    ]
    reference = [standard.preencode_sample(sample) for sample in samples]

    fast = _encoder(processor, fast=True)
    assert "getattr" in vars(_environment(processor))
    for sample, before in zip(samples, reference):
        after = fast.preencode_sample(sample)
        assert after.length == before.length
        assert after.packing_cost == before.packing_cost
        assert after.__key__ == before.__key__
        assert after.__restore_key__ == before.__restore_key__
        assert len(after.message_log) == len(before.message_log)
        for left, right in zip(before.message_log, after.message_log):
            assert torch.equal(left["token_ids"], right["token_ids"])
            assert torch.equal(left["token_loss_mask"], right["token_loss_mask"])


@pytest.mark.parametrize("cache_action", ["clear", "evict"])
def test_native_preencode_recovers_after_cache_replacement(
    processor: PixtralProcessor, cache_action: str
) -> None:
    encoder = _encoder(processor, fast=True)
    original = _environment(processor)
    if cache_action == "clear":
        chat_template_utils._compile_jinja_template.cache_clear()
    else:
        for index in range(129):
            chat_template_utils._compile_jinja_template(f"unused {index}")
    replacement = _environment(processor)
    assert replacement is not original
    assert "getattr" not in vars(replacement)
    encoder.preencode_sample(_sample(example_cases(False)[0]["payload"]))
    assert "getattr" in vars(replacement)


def test_train_and_validation_construction_share_one_hook(
    processor: PixtralProcessor,
) -> None:
    _encoder(processor, fast=True)
    hook = _environment(processor).getattr
    _encoder(processor, fast=True)
    assert _environment(processor).getattr is hook


def test_default_prompt_cannot_enable_the_slow_fallback_wrapper() -> None:
    with pytest.raises(ValueError, match="default template cannot benefit"):
        EnergonTaskEncoderOptions(
            prompt_format="nemotron-h-5p5-reasoning", fast_chat_template_lookup=True
        )


def test_unsupported_encoder_rejects_the_option(processor: PixtralProcessor) -> None:
    with pytest.raises(ValueError, match="fast_chat_template_lookup"):
        _encoder(processor, fast=True, name="nemotron_multimodal")


@pytest.mark.parametrize("with_snapshot", [False, True])
@pytest.mark.parametrize("name", ["nemotron_multimodal", "nemotron4_multimodal"])
def test_disabled_option_can_restore_an_identity_without_the_new_key(
    name: str, with_snapshot: bool
) -> None:
    def config(options: dict[str, Any]) -> EnergonLoaderConfig:
        return EnergonLoaderConfig(
            model_family="nemotron",
            task_encoder=EnergonTaskEncoderConfig(name=name, options=options),
        )

    class LoaderState:
        def __init__(self) -> None:
            self.restored = None

        def save_state_rank(self) -> dict[str, int]:
            return {"next": 17}

        def restore_state_rank(self, state: Any) -> None:
            self.restored = state

    options = {"prompt_format": "nemotron6-moe"}
    old_identity = {"loader": _identity_loader_config(config(options))}
    new_config = config({**options, "fast_chat_template_lookup": False})
    if with_snapshot:
        new_config.construction_snapshot = EnergonConstructionSnapshotConfig(
            mode="auto"
        )
    new_identity = {"loader": _identity_loader_config(new_config)}
    state = EnergonSFTDataLoader(LoaderState(), identity=old_identity).state_dict()
    restored = LoaderState()
    EnergonSFTDataLoader(restored, identity=new_identity).load_state_dict(state)
    assert restored.restored == {"next": 17}
    assert new_config.task_encoder.options["fast_chat_template_lookup"] is False

    if name == "nemotron4_multimodal":
        enabled_identity = {
            "loader": _identity_loader_config(
                config({**options, "fast_chat_template_lookup": True})
            )
        }
        with pytest.raises(ValueError, match="fast_chat_template_lookup"):
            EnergonSFTDataLoader(
                LoaderState(), identity=enabled_identity
            ).load_state_dict(state)


def _forked_preencode(encoder: Any, sample: Any, queue: Any) -> None:
    inherited = "getattr" in vars(_environment(encoder.adapter.processor))
    chat_template_utils._compile_jinja_template.cache_clear()
    output = encoder.preencode_sample(sample)
    queue.put(
        (
            inherited,
            "getattr" in vars(_environment(encoder.adapter.processor)),
            output.message_log[0]["token_ids"].tolist(),
            output.message_log[0]["token_loss_mask"].tolist(),
        )
    )


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(), reason="Energon forks"
)
@pytest.mark.parametrize("parent_lock_held", [False, True])
def test_forked_worker_inherits_and_reinstalls_the_hook(
    processor: PixtralProcessor,
    parent_lock_held: bool,
) -> None:
    encoder = _encoder(processor, fast=True)
    sample = _sample(example_cases(False)[0]["payload"])
    expected = encoder.preencode_sample(sample).message_log[0]
    context = multiprocessing.get_context("fork")
    queue = context.Queue()
    child = context.Process(target=_forked_preencode, args=(encoder, sample, queue))
    acquired, release = threading.Event(), threading.Event()

    def hold_install_lock() -> None:
        with jinja_lookup._G_INSTALL_LOCK:
            acquired.set()
            release.wait(timeout=60)

    holder = threading.Thread(target=hold_install_lock)
    if parent_lock_held:
        holder.start()
        assert acquired.wait(timeout=10)
    try:
        child.start()
        inherited, restored, tokens, mask = queue.get(timeout=30)
        child.join(timeout=30)
        assert child.exitcode == 0
        assert inherited and restored
        assert tokens == expected["token_ids"].tolist()
        assert mask == expected["token_loss_mask"].tolist()
    finally:
        if child.is_alive():
            child.terminate()
            child.join(timeout=10)
        if parent_lock_held:
            release.set()
            holder.join(timeout=10)
        queue.close()
