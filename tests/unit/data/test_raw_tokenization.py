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

import copy
import json
import multiprocessing
import pickle
import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import tokenizers
import torch
from tokenizers import decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from nemo_rl.data.energon.multimodal.task_encoders import (
    nemotron4_tokenization as task_tokens,
)
from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_multimodal import (
    Nemotron4MultiModalProcessorAdapter,
)
from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_tokenization import (
    _raw_tokens_and_mask,
)
from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_visual import (
    _NemotronVisualProcessorAdapter,
    _tokenize_nemotron_sample,
)
from nemo_rl.data.energon.multimodal.types import CanonicalSFTSample
from nemo_rl.data.energon.startup_optimizations import raw_boundaries as raw
from nemo_rl.data.energon.startup_optimizations.raw_tokenization import (
    HFBytes,
    byte_vocab,
    create_raw_tokenizer,
)


def _preencode_in_worker(
    encoder: _NemotronVisualProcessorAdapter, sample: CanonicalSFTSample
) -> tuple[list[int], list[int], dict[str, int], bool]:
    encoded = encoder.preencode(sample).message_log[0]
    return (
        encoded["token_ids"].tolist(),
        encoded["token_loss_mask"].tolist(),
        encoder._raw_tokenizer.stats,
        encoder._raw_tokenizer.original_tokenizer is encoder.processor.tokenizer,
    )


class RawBoundariesTest(unittest.TestCase):
    def test_unicode_masks_and_boundary_fallback(self):
        backend = tokenizers.Tokenizer(models.BPE())
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()
        backend.train_from_iterator(
            ["hello world hello world", "🙂 中文 é answer user assistant"],
            trainers.BpeTrainer(
                vocab_size=290, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
            ),
        )
        config = json.loads(backend.to_str())

        class Tokenizer:
            def __call__(self, text, **kwargs):
                encoded = backend.encode(text, add_special_tokens=False)
                return dict(input_ids=encoded.ids, offset_mapping=encoded.offsets)

            def encode(self, text, **kwargs):
                return backend.encode(text, add_special_tokens=False).ids

        tokenizer = Tokenizer()
        reference = _raw_tokens_and_mask
        engine = HFBytes(backend)
        adapter = raw.ByteBoundaries(
            config,
            engine,
            reference,
            lengths=raw.token_byte_lengths(byte_vocab(config)),
            original_tokenizer=tokenizer,
        )
        self.assertTrue(adapter.eligible)
        cases = [
            [
                dict(role="user", content="hel"),
                dict(role="assistant", content="lo world"),
            ],
            [dict(role="assistant", content="🙂 中文 é")],
            [dict(role="assistant", content="")],
        ]
        rng = random.Random(1729)
        for _ in range(1000):
            cases.append(
                [
                    dict(
                        role=rng.choice(["assistant", "user", "tool"]),
                        content="".join(
                            rng.choices("ab é中🙂\n ", k=rng.randrange(1, 40))
                        ),
                    )
                    for _ in range(rng.randrange(1, 6))
                ]
            )
        for messages in cases:
            try:
                expected = reference(messages, tokenizer)
            except ValueError as error:
                with self.assertRaisesRegex(ValueError, str(error)):
                    adapter(messages, tokenizer)
                continue
            actual = adapter(messages, tokenizer)
            self.assertTrue(
                all(
                    torch.equal(a, b) and a.dtype == b.dtype
                    for a, b in zip(expected, actual)
                )
            )
        self.assertGreater(adapter.stats["fast_calls"], 0)
        self.assertGreater(adapter.stats["fallback_calls"], 0)
        with patch.object(engine, "decode", wraps=engine.decode) as decode:
            actual = adapter(cases[0], tokenizer)
            decode.assert_not_called()
            self.assertTrue(
                all(
                    torch.equal(a, b)
                    for a, b in zip(actual, reference(cases[0], tokenizer))
                )
            )
        aligned = [dict(role="assistant", content="hello world")]
        with patch.object(engine, "decode", return_value=b"hello WORLD") as decode:
            before_fallback = adapter.stats["fallback_calls"]
            before_roundtrip = adapter.stats["roundtrip_mismatches"]
            actual = adapter(aligned, tokenizer)
            decode.assert_called_once()
            self.assertEqual(adapter.stats["fallback_calls"], before_fallback + 1)
            self.assertEqual(
                adapter.stats["roundtrip_mismatches"], before_roundtrip + 1
            )
            self.assertTrue(
                all(
                    torch.equal(a, b)
                    for a, b in zip(actual, reference(aligned, tokenizer))
                )
            )
        alternate = Tokenizer()
        before = adapter.stats["fallback_calls"]
        adapter(cases[0], alternate)
        self.assertEqual(adapter.stats["fallback_calls"], before + 1)
        for changed in ("normalizer", "padding", "truncation"):
            invalid = copy.deepcopy(config)
            invalid[changed] = dict(type="Unsupported")
            self.assertFalse(raw.lossless_byte_level(invalid))


class NativeRawIntegrationTest(unittest.TestCase):
    def test_eligibility_logging(self) -> None:
        backend = tokenizers.Tokenizer(models.BPE({"a": 0}, merges=[]))
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
        cases = [
            (SimpleNamespace(), "not a Hugging Face fast tokenizer"),
            (
                PreTrainedTokenizerFast(
                    tokenizer_object=backend, split_special_tokens=True
                ),
                "split_special_tokens",
            ),
        ]
        for vocab, reason in (
            ({}, "empty vocabulary"),
            ({"🙂": 0}, "vocabulary is not ByteLevel-compatible"),
        ):
            unusual = tokenizers.Tokenizer(models.BPE(vocab, merges=[]))
            unusual.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
            unusual.decoder = decoders.ByteLevel()
            cases.append((PreTrainedTokenizerFast(tokenizer_object=unusual), reason))
        unsupported = tokenizers.Tokenizer(
            models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")
        )
        cases.append(
            (
                PreTrainedTokenizerFast(tokenizer_object=unsupported),
                "not a lossless ByteLevel pipeline",
            )
        )
        for unsupported_tokenizer, reason in cases:
            with (
                self.subTest(reason=reason),
                self.assertLogs(
                    "nemo_rl.data.energon.startup_optimizations.raw_tokenization",
                    level="INFO",
                ) as logs,
            ):
                self.assertIsNone(
                    create_raw_tokenizer(unsupported_tokenizer, _raw_tokens_and_mask)
                )
            self.assertEqual(len(logs.records), 1)
            self.assertIn(reason, logs.output[0])
        with self.assertLogs(
            "nemo_rl.data.energon.startup_optimizations.raw_tokenization", level="INFO"
        ) as logs:
            self.assertIsNotNone(create_raw_tokenizer(tokenizer, _raw_tokens_and_mask))
        self.assertEqual(len(logs.records), 1)
        self.assertIn("fast path enabled", logs.output[0])

    def test_encoder_owned_tokenizer_fallback_and_serialization(self):
        backend = tokenizers.Tokenizer(models.BPE())
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()
        backend.train_from_iterator(
            ["hello world 🙂 中文 é assistant user"],
            trainers.BpeTrainer(
                vocab_size=290,
                initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                special_tokens=["<image>", "<so_embedding>"],
            ),
        )
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend,
            additional_special_tokens=["<image>", "<so_embedding>"],
        )
        processor = SimpleNamespace(
            tokenizer=tokenizer,
            image_processor=SimpleNamespace(
                patch_size=16,
                min_num_patches=4,
                max_num_patches=1024,
                _downsample_factor=2,
                video_target_num_patches=256,
            ),
            image_token_id=tokenizer.convert_tokens_to_ids("<image>"),
            apply_chat_template=tokenizer.apply_chat_template,
        )
        original = task_tokens._raw_tokens_and_mask
        before = tokenizer.backend_tokenizer.to_str()
        owner = _NemotronVisualProcessorAdapter(
            processor=processor, max_sequence_length=4096
        )
        self.assertIsNotNone(owner._raw_tokenizer)
        self.assertIs(task_tokens._raw_tokens_and_mask, original)
        self.assertEqual(before, tokenizer.backend_tokenizer.to_str())
        messages = [
            dict(role="user", content="hello"),
            dict(role="assistant", content=" world 🙂 中文 é"),
        ]
        sample = SimpleNamespace(
            tools=None, __subflavors__={"skip_chat_template": True}, messages=messages
        )
        kwargs = dict(
            processor=processor,
            prompt_format="nemotron-h-5p5-reasoning",
            image_token_id=processor.image_token_id,
        )
        expected = _tokenize_nemotron_sample(sample, messages, **kwargs)
        got = _tokenize_nemotron_sample(
            sample, messages, raw_tokenizer=owner._raw_tokenizer, **kwargs
        )
        for want, actual in zip(expected, got, strict=True):
            for key in ("token_ids", "token_loss_mask"):
                self.assertTrue(torch.equal(want[key], actual[key]))
        restored = pickle.loads(pickle.dumps(owner))
        self.assertIs(
            restored._raw_tokenizer.original_tokenizer, restored.processor.tokenizer
        )
        self.assertTrue(
            all(
                torch.equal(a, b)
                for a, b in zip(
                    original(messages, tokenizer),
                    restored._raw_tokenizer(messages, restored.processor.tokenizer),
                )
            )
        )
        other = _NemotronVisualProcessorAdapter(
            processor=processor, max_sequence_length=4096
        )
        self.assertIsNot(owner._raw_tokenizer, other._raw_tokenizer)
        canonical = CanonicalSFTSample(
            __key__="raw-native",
            __restore_key__=(),
            __subflavors__={"skip_chat_template": True},
            __sources__=(),
            messages=messages,
            media=[],
            tools=None,
        )
        cases = [
            (messages, 1, 0),
            (
                [
                    dict(role="user", content="hello "),
                    dict(role="assistant", content="world 🙂 中文 é"),
                ],
                0,
                1,
            ),
        ]
        with multiprocessing.get_context("spawn").Pool(1) as pool:
            for adapter_type in (
                _NemotronVisualProcessorAdapter,
                Nemotron4MultiModalProcessorAdapter,
            ):
                for turns, fast_calls, fallback_calls in cases:
                    with self.subTest(adapter=adapter_type.__name__, fast=fast_calls):
                        canonical.messages = turns
                        encoder = adapter_type(
                            processor=processor, max_sequence_length=4096
                        )
                        expected_tokens = original(turns, tokenizer)
                        encoded = encoder.preencode(canonical).message_log[0]
                        self.assertEqual(
                            encoder._raw_tokenizer.stats["fast_calls"], fast_calls
                        )
                        self.assertEqual(
                            encoder._raw_tokenizer.stats["fallback_calls"],
                            fallback_calls,
                        )
                        self.assertTrue(
                            torch.equal(encoded["token_ids"], expected_tokens[0])
                        )
                        self.assertTrue(
                            torch.equal(encoded["token_loss_mask"], expected_tokens[1])
                        )
                        restored = pickle.loads(pickle.dumps(encoder))
                        spawned = pool.apply(
                            _preencode_in_worker, (restored, canonical)
                        )
                        self.assertEqual(spawned[0], expected_tokens[0].tolist())
                        self.assertEqual(spawned[1], expected_tokens[1].tolist())
                        self.assertEqual(spawned[2]["fast_calls"], 2 * fast_calls)
                        self.assertEqual(
                            spawned[2]["fallback_calls"], 2 * fallback_calls
                        )
                        self.assertTrue(spawned[3])
        self.assertIsNone(create_raw_tokenizer(SimpleNamespace(), original))
        for vocab in ({}, {"🙂": 0}):
            unusual = tokenizers.Tokenizer(models.BPE(vocab, merges=[]))
            unusual.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
            unusual.decoder = decoders.ByteLevel()
            self.assertIsNone(
                create_raw_tokenizer(
                    PreTrainedTokenizerFast(tokenizer_object=unusual), original
                )
            )
        unsupported = tokenizers.Tokenizer(
            models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")
        )
        self.assertIsNone(
            create_raw_tokenizer(
                PreTrainedTokenizerFast(
                    tokenizer_object=unsupported, unk_token="[UNK]"
                ),
                original,
            )
        )
