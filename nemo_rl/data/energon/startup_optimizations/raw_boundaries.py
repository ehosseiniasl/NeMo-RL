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

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray


def lossless_byte_level(config):
    """Restrict byte-boundary inference to a lossless, position-preserving pipeline."""
    model = config.get("model") or {}
    if model.get("type") != "BPE" or model.get("dropout") not in (None, 0):
        return False
    if any(
        model.get(k)
        for k in (
            "unk_token",
            "continuing_subword_prefix",
            "end_of_word_suffix",
            "byte_fallback",
        )
    ):
        return False
    if (
        config.get("normalizer") is not None
        or config.get("padding") is not None
        or config.get("truncation") is not None
    ):
        return False
    pre = config.get("pre_tokenizer") or {}
    parts = pre.get("pretokenizers", []) if pre.get("type") == "Sequence" else [pre]
    if (
        not parts
        or parts[-1].get("type") != "ByteLevel"
        or parts[-1].get("add_prefix_space", True)
    ):
        return False
    if any(
        p.get("type") != "Split" or p.get("behavior") != "Isolated" for p in parts[:-1]
    ):
        return False
    # ByteLevel trimming is a postprocessor operation. Permit only a pass-through
    # template (or no postprocessor), never a ByteLevel/Roberta trimming processor.
    post = config.get("post_processor")
    if post is not None and (
        post.get("type") != "TemplateProcessing"
        or post.get("single") != [{"Sequence": {"id": "A", "type_id": 0}}]
    ):
        return False
    if (config.get("decoder") or {}).get("type") != "ByteLevel":
        return False
    if any(
        t.get("lstrip")
        or t.get("rstrip")
        or t.get("normalized")
        or not t.get("content")
        for t in config.get("added_tokens", [])
    ):
        return False
    return True


def token_byte_lengths(vocab: Mapping[int, bytes]) -> NDArray[np.int64]:
    """Build a compact lookup table without retaining the byte vocabulary."""
    lengths = np.zeros(max(vocab, default=-1) + 1, dtype=np.int64)
    for token_id, token_bytes in vocab.items():
        lengths[token_id] = len(token_bytes)
    return lengths


class ByteBoundaries:
    """Use native token byte lengths only when each turn ends on a token boundary.

    The full conversation is encoded once; turns are never tokenized separately.
    A native decode-to-bytes check protects the lossless assumption per input.
    Fallback preserves the existing behavior for straddling boundaries/settings.
    """

    def __init__(
        self,
        config: dict[str, Any],
        engine: Any,
        reference: Callable[
            [list[dict[str, Any]], Any], tuple[torch.Tensor, torch.Tensor]
        ],
        *,
        lengths: NDArray[np.int64],
        original_tokenizer: Any = None,
    ) -> None:
        self.engine = engine
        self.reference = reference
        self.original_tokenizer = original_tokenizer
        self.eligible = lossless_byte_level(config)
        self.stats = {"fast_calls": 0, "fallback_calls": 0, "roundtrip_mismatches": 0}
        self.lengths = lengths

    def fallback(self, messages, tokenizer):
        self.stats["fallback_calls"] += 1
        return self.reference(messages, tokenizer)

    def __call__(self, messages, tokenizer):
        if (
            not self.eligible
            or not len(self.lengths)
            or not messages
            or any(not m["content"] for m in messages)
            or (
                self.original_tokenizer is not None
                and tokenizer is not self.original_tokenizer
            )
        ):
            return self.fallback(messages, tokenizer)
        try:
            turns = [m["content"].encode("utf-8") for m in messages]
        except (UnicodeEncodeError, AttributeError):
            return self.fallback(messages, tokenizer)
        text = b"".join(turns)
        ids = self.engine.encode(text)
        if not len(ids) or int(ids.max()) >= len(self.lengths):
            return self.fallback(messages, tokenizer)
        lengths = self.lengths[ids]
        if np.any(lengths <= 0):
            return self.fallback(messages, tokenizer)
        ends = np.cumsum(lengths, dtype=np.int64)
        turn_ends = np.cumsum([len(turn) for turn in turns], dtype=np.int64)
        if int(ends[-1]) != len(text):
            return self.fallback(messages, tokenizer)
        indices = np.searchsorted(ends, turn_ends, side="left")
        if np.any(indices >= len(ids)) or not np.array_equal(ends[indices], turn_ends):
            return self.fallback(messages, tokenizer)
        # Reject ambiguous boundaries before paying for a full decode round trip.
        if self.engine.decode(ids) != text:
            self.stats["roundtrip_mismatches"] += 1
            return self.fallback(messages, tokenizer)
        boundaries = indices + 1
        tokens = torch.from_numpy(ids.astype(np.int64))
        mask = torch.zeros_like(tokens)
        begin = 0
        for message, end in zip(messages, boundaries.tolist()):
            if message["role"] == "assistant":
                mask[begin:end] = 1
            begin = end
        self.stats["fast_calls"] += 1
        return tokens, mask
