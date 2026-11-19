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

"""Installed Gigatoken selection, ownership and worker serialization."""

import multiprocessing
import pickle
import random
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from tokenizers import (
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    trainers,
)
from transformers import PreTrainedTokenizerFast

from nemo_rl.data.energon.config import EnergonTaskEncoderOptions
from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_tokenization import (
    _raw_tokens_and_mask,
)
from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_visual import (
    _NemotronVisualProcessorAdapter,
)
from nemo_rl.data.energon.startup_optimizations import gigatoken_tokenizer
from nemo_rl.data.energon.startup_optimizations.raw_tokenization import (
    create_raw_tokenizer,
)


@pytest.fixture
def tokenizer() -> PreTrainedTokenizerFast:
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(
        ["hello world 🙂 中文 é assistant user"],
        trainers.BpeTrainer(
            vocab_size=290,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=["<image>"],
        ),
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, additional_special_tokens=["<image>"]
    )


@pytest.mark.parametrize("boundary,fast,fallback", [("\n", 1, 0), (" ", 0, 1)])
def test_single_setting_owns_engine_without_mutating_tokenizer(
    tokenizer: PreTrainedTokenizerFast, boundary: str, fast: int, fallback: int
) -> None:
    options = EnergonTaskEncoderOptions(tokenizer_backend="gigatoken")
    original_encode = tokenizer.encode.__func__
    original_path = sys.path[:]
    processor = SimpleNamespace(
        tokenizer=tokenizer,
        image_token_id=tokenizer.convert_tokens_to_ids("<image>"),
        apply_chat_template=tokenizer.apply_chat_template,
    )
    messages = [
        dict(role="user", content="hello" + boundary),
        dict(role="assistant", content="world 🙂 中文 é"),
    ]
    expected = _raw_tokens_and_mask(messages, tokenizer)
    owner = _NemotronVisualProcessorAdapter(
        processor=processor,
        max_sequence_length=4096,
        tokenizer_backend=options.tokenizer_backend,
    )
    assert owner._raw_tokenizer is not None
    assert isinstance(owner._raw_tokenizer.engine, gigatoken_tokenizer.GigatokenBytes)
    assert tokenizer.encode.__func__ is original_encode
    actual = owner._raw_tokenizer(messages, tokenizer)
    assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))
    assert owner._raw_tokenizer.stats == dict(
        fast_calls=fast, fallback_calls=fallback, roundtrip_mismatches=0
    )
    assert tokenizer.encode.__func__ is original_encode
    assert sys.path == original_path


def test_installed_backend_does_not_construct_gigatoken(
    tokenizer: PreTrainedTokenizerFast,
) -> None:
    with patch.object(
        gigatoken_tokenizer,
        "GigatokenBytes",
        side_effect=AssertionError("Gigatoken must be explicitly selected"),
    ):
        adapter = create_raw_tokenizer(tokenizer, _raw_tokens_and_mask)
        messages = [dict(role="assistant", content="hello world 🙂")]
        actual = adapter(messages, tokenizer)
    expected = _raw_tokens_and_mask(messages, tokenizer)
    assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))
    assert adapter.stats["fast_calls"] == 1


def test_factory_rejects_unknown_backend(tokenizer: PreTrainedTokenizerFast) -> None:
    with pytest.raises(ValueError, match="Unsupported tokenizer_backend"):
        create_raw_tokenizer(
            tokenizer, _raw_tokens_and_mask, tokenizer_backend="unsupported"
        )


def test_real_engine_matches_hf_ids(tokenizer: PreTrainedTokenizerFast) -> None:
    adapter = create_raw_tokenizer(
        tokenizer, _raw_tokens_and_mask, tokenizer_backend="gigatoken"
    )
    rng = random.Random(1729)
    cases = [
        "",
        "hello world",
        "🙂中文é",
        "\x00\n\r ",
        "a<image>b",
        "<image><image>",
    ] + [
        "".join(rng.choices("a é中🙂\n ", k=rng.randrange(1, 200))) for _ in range(1000)
    ]
    for text in cases:
        assert adapter.engine.encode(text.encode()).tolist() == tokenizer.encode(
            text, add_special_tokens=False
        )


@pytest.mark.parametrize("setting", ["slow", "split_special_tokens", "normalizer"])
def test_rejects_unsupported_tokenizer_before_engine_construction(
    tokenizer: PreTrainedTokenizerFast, setting: str
) -> None:
    if setting == "slow":
        selected = None
    else:
        selected = tokenizer
        if setting == "split_special_tokens":
            tokenizer.split_special_tokens = True
        else:
            tokenizer.backend_tokenizer.normalizer = normalizers.Lowercase()
    with patch.object(
        gigatoken_tokenizer,
        "GigatokenBytes",
        side_effect=AssertionError("Unsupported settings must fail before loading"),
    ):
        with pytest.raises(ValueError, match="Gigatoken backend requires"):
            create_raw_tokenizer(
                selected, _raw_tokens_and_mask, tokenizer_backend="gigatoken"
            )


def test_rejects_wrong_installed_version(tokenizer: PreTrainedTokenizerFast) -> None:
    with patch.object(
        gigatoken_tokenizer.importlib.metadata, "version", return_value="0.10.0"
    ):
        with pytest.raises(ValueError, match="requires Gigatoken 0.11.0"):
            create_raw_tokenizer(
                tokenizer, _raw_tokens_and_mask, tokenizer_backend="gigatoken"
            )


def test_rejects_mismatched_vocabulary(tokenizer: PreTrainedTokenizerFast) -> None:
    with patch.object(
        gigatoken_tokenizer,
        "GigatokenBytes",
        return_value=SimpleNamespace(backend=SimpleNamespace(vocab={})),
    ):
        with pytest.raises(ValueError, match="vocabulary does not match"):
            create_raw_tokenizer(
                tokenizer, _raw_tokens_and_mask, tokenizer_backend="gigatoken"
            )


def _spawned_encode(serialized: bytes) -> tuple[list[int], list[int]]:
    adapter = pickle.loads(serialized)
    messages = [dict(role="assistant", content="hello\nworld 🙂 中文 <image>")]
    actual = adapter(messages, adapter.original_tokenizer)
    expected = _raw_tokens_and_mask(messages, adapter.original_tokenizer)
    assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))
    assert adapter.stats["fast_calls"] == 1
    return actual[0].tolist(), actual[1].tolist()


def test_adapter_rebuilds_in_spawned_worker(tokenizer: PreTrainedTokenizerFast) -> None:
    adapter = create_raw_tokenizer(
        tokenizer, _raw_tokens_and_mask, tokenizer_backend="gigatoken"
    )
    serialized = pickle.dumps(adapter)
    expected = _spawned_encode(serialized)
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        actual = pool.apply(_spawned_encode, (serialized,))
    assert actual == expected
