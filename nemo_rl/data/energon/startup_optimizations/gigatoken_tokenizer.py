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

"""Encoder-owned Gigatoken engine for raw conversation tokenization."""

import importlib.metadata
import json
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from transformers import PreTrainedTokenizerFast

from nemo_rl.data.energon.startup_optimizations.raw_boundaries import (
    ByteBoundaries,
    lossless_byte_level,
    token_byte_lengths,
)
from nemo_rl.data.energon.startup_optimizations.raw_tokenization import byte_vocab


class GigatokenBytes:
    """Own a pinned Gigatoken engine and rebuild it in spawned loader workers."""

    def __init__(self, config_text: str) -> None:
        # Avoid loading the native dependency before tokenizer eligibility checks.
        import gigatoken

        if importlib.metadata.version("gigatoken") != "0.11.0":
            raise ValueError(
                "The gigatoken backend requires Gigatoken 0.11.0; "
                "run uv sync --locked in the runtime environment."
            )
        self._config_text = config_text
        self.backend = gigatoken.Tokenizer.from_json(config_text)

    def encode(self, text: bytes) -> NDArray[np.uint32]:
        return self.backend.encode(text)

    def decode(self, ids: NDArray[np.uint32]) -> bytes:
        return self.backend.decode(ids)

    def __reduce__(self) -> tuple[type["GigatokenBytes"], tuple[str]]:
        return type(self), (self._config_text,)


def create_gigatoken_raw_tokenizer(
    tokenizer: Any,
    reference: Callable[[list[dict[str, Any]], Any], tuple[torch.Tensor, torch.Tensor]],
) -> ByteBoundaries:
    """Build an encoder-owned Gigatoken engine for a lossless ByteLevel tokenizer."""
    if not isinstance(tokenizer, PreTrainedTokenizerFast):
        raise ValueError("The Gigatoken backend requires PreTrainedTokenizerFast")
    config_text = tokenizer.backend_tokenizer.to_str()
    config = json.loads(config_text)
    if tokenizer.split_special_tokens or not lossless_byte_level(config):
        raise ValueError(
            "The Gigatoken backend requires lossless ByteLevel BPE and "
            "split_special_tokens=False"
        )
    try:
        vocab = byte_vocab(config)
    except (KeyError, UnicodeEncodeError) as error:
        raise ValueError(
            "The Gigatoken backend requires a ByteLevel vocabulary"
        ) from error
    if not vocab:
        raise ValueError(
            "The Gigatoken backend requires a nonempty ByteLevel vocabulary"
        )
    engine = GigatokenBytes(config_text)
    if vocab != engine.backend.vocab:
        raise ValueError(
            "Gigatoken vocabulary does not match byte-boundary interpretation"
        )
    return ByteBoundaries(
        config,
        engine,
        reference,
        lengths=token_byte_lengths(vocab),
        original_tokenizer=tokenizer,
    )
