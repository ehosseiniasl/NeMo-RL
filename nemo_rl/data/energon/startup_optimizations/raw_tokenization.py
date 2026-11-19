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

import json
import logging
from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import tokenizers
import torch
from numpy.typing import NDArray
from transformers import PreTrainedTokenizerFast

from nemo_rl.data.energon.startup_optimizations.raw_boundaries import (
    ByteBoundaries,
    lossless_byte_level,
    token_byte_lengths,
)

logger = logging.getLogger(__name__)


def byte_vocab(config: dict[str, Any]) -> dict[int, bytes]:
    # Invert the ByteLevel alphabet without decoding incomplete UTF-8 tokens.
    values = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    characters = values[:]
    extra = 0
    for value in range(256):
        if value not in values:
            values.append(value)
            characters.append(256 + extra)
            extra += 1
    inverse = {chr(character): value for value, character in zip(values, characters)}
    result = {
        index: bytes(inverse[c] for c in token)
        for token, index in config["model"]["vocab"].items()
    }
    for item in config.get("added_tokens", []):
        result[item["id"]] = item["content"].encode("utf-8")
    return result


class HFBytes:
    def __init__(self, backend: Any) -> None:
        self.backend = backend

    def encode(self, text: bytes) -> NDArray[np.uint32]:
        encoded = self.backend.encode_batch_fast(
            [text.decode("utf-8")], add_special_tokens=False
        )[0]
        return np.asarray(encoded.ids, dtype=np.uint32)

    def decode(self, ids: NDArray[np.uint32]) -> bytes:
        return self.backend.decode(ids.tolist(), skip_special_tokens=False).encode(
            "utf-8"
        )


def create_raw_tokenizer(
    tokenizer: Any,
    reference: Callable[[list[dict[str, Any]], Any], tuple[torch.Tensor, torch.Tensor]],
    *,
    tokenizer_backend: Literal["installed", "gigatoken"] = "installed",
) -> ByteBoundaries | None:
    """Build an encoder-owned fast path without changing the tokenizer or module.

    Unsupported tokenizer configurations retain the reference implementation for
    the installed backend; explicitly selecting Gigatoken requires eligibility.
    Configure the tokenizer before constructing the encoder; rebuild the encoder
    after changing its vocabulary or normalization settings.
    """
    if tokenizer_backend == "gigatoken":
        # The native backend is loaded only when selected.
        from nemo_rl.data.energon.startup_optimizations.gigatoken_tokenizer import (
            create_gigatoken_raw_tokenizer,
        )

        return create_gigatoken_raw_tokenizer(tokenizer, reference)
    if tokenizer_backend != "installed":
        raise ValueError(
            f"Unsupported tokenizer_backend {tokenizer_backend!r}; "
            "expected 'installed' or 'gigatoken'."
        )
    if not isinstance(tokenizer, PreTrainedTokenizerFast):
        logger.info(
            "Raw tokenization fast path disabled: not a Hugging Face fast tokenizer"
        )
        return None
    config_text = tokenizer.backend_tokenizer.to_str()
    config = json.loads(config_text)
    if tokenizer.split_special_tokens:
        logger.info(
            "Raw tokenization fast path disabled: split_special_tokens is enabled"
        )
        return None
    if not lossless_byte_level(config):
        logger.info(
            "Raw tokenization fast path disabled: not a lossless ByteLevel pipeline"
        )
        return None
    backend = tokenizers.Tokenizer.from_str(config_text)
    backend.no_padding()
    backend.no_truncation()
    try:
        lengths = token_byte_lengths(byte_vocab(config))
    except (KeyError, UnicodeEncodeError):
        # Some otherwise eligible tokenizers contain non-ByteLevel vocabulary
        # entries. The normal offset path remains valid for those tokenizers.
        logger.info(
            "Raw tokenization fast path disabled: vocabulary is not ByteLevel-compatible"
        )
        return None
    if not len(lengths):
        logger.info("Raw tokenization fast path disabled: empty vocabulary")
        return None
    adapter = ByteBoundaries(
        config,
        HFBytes(backend),
        reference,
        lengths=lengths,
        original_tokenizer=tokenizer,
    )
    logger.info(
        "Raw tokenization fast path enabled: lossless ByteLevel token boundaries"
    )
    return adapter
