# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""Real sharding and native forest arithmetic without importing model runtimes.

Only the actual setup expression and unchanged native functions are compiled
from source. NamedSharding and NumPy are imported normally; no Torch stubs,
actors, models, tensors or checkpoint payloads are used.
"""

import ast
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import TestCase

import numpy as np

from nemo_rl.distributed.named_sharding import NamedSharding

ROOT = Path(__file__).resolve().parents[3]


def native_function(relative_path: str, *, name: str) -> Any:
    path = ROOT / relative_path
    nodes = [
        node
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    assert len(nodes) == 1
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            nodes[0],
        ],
        type_ignores=[],
    )
    namespace = {"np": np, "math": math, "NamedSharding": NamedSharding}
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace[name]


def selected_dp(consumer: SimpleNamespace) -> int:
    path = ROOT / "nemo_rl/algorithms/single_controller_utils/setup.py"
    calls = [
        node
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "forest_execution_row_multiple"
    ]
    assert len(calls) == 1
    expression = next(
        keyword.value for keyword in calls[0].keywords if keyword.arg == "dp_size"
    )
    return eval(
        compile(ast.Expression(expression), str(path), "eval"), {"trainer": consumer}
    )


class MimoForestAlignmentTests(TestCase):
    def consumer(
        self, *, mimo: bool, dp: int = 2, packing: bool = True
    ) -> SimpleNamespace:
        worker_sharding = native_function(
            "nemo_rl/models/megatron/mimo.py", name="mimo_worker_sharding"
        )
        sharding = (
            worker_sharding(48)
            if mimo
            else NamedSharding(
                np.arange(dp * 4).reshape(dp, 4), ["data_parallel", "tensor_parallel"]
            )
        )
        consumer = SimpleNamespace(
            cfg={
                "megatron_cfg": {"enabled": True, "mimo": {} if mimo else None},
                "sequence_packing": {"enabled": packing},
                "dynamic_batching": {"enabled": False},
                "train_micro_batch_size": 1,
                "logprob_batch_size": 1,
            },
            sharding_annotations=sharding,
            mimo_config=SimpleNamespace(
                parallelism={
                    "module_parallelisms": {"language": {"data_parallel_size": dp}}
                }
            )
            if mimo
            else None,
        )
        getter = native_function(
            "nemo_rl/models/policy/lm_policy.py", name="data_parallel_size"
        )
        consumer.data_parallel_size = getter.fget(consumer)
        return consumer

    def multiple(self, consumer: SimpleNamespace, *, logprobs: bool) -> int:
        native = native_function(
            "nemo_rl/algorithms/single_controller_utils/config.py",
            name="forest_execution_row_multiple",
        )
        return native(
            consumer.cfg, dp_size=selected_dp(consumer), logprobs_required=logprobs
        )

    def test_mimo_worker_axis_uses_native_language_dp_for_packed_rows(self) -> None:
        consumer = self.consumer(mimo=True)
        self.assertIsInstance(consumer.sharding_annotations, NamedSharding)
        self.assertEqual(consumer.sharding_annotations.names, ["worker"])
        self.assertEqual(consumer.sharding_annotations.size, 48)
        with self.assertRaises(KeyError):
            consumer.sharding_annotations.get_axis_size("data_parallel")
        for logprobs in (False, True):
            with self.subTest(logprobs=logprobs):
                self.assertEqual(self.multiple(consumer, logprobs=logprobs), 2)

    def test_non_mimo_uses_real_dp_axis_and_native_fixed_batch_multiple(self) -> None:
        consumer = self.consumer(mimo=False, dp=3, packing=False)
        consumer.cfg.update(train_micro_batch_size=2, logprob_batch_size=3)
        self.assertEqual(selected_dp(consumer), 3)
        self.assertEqual(self.multiple(consumer, logprobs=False), 6)
        self.assertEqual(self.multiple(consumer, logprobs=True), 18)

    def test_missing_non_mimo_axis_remains_an_error(self) -> None:
        consumer = self.consumer(mimo=True)
        consumer.cfg["megatron_cfg"]["mimo"] = None
        with self.assertRaises(KeyError):
            selected_dp(consumer)

    def test_invalid_language_dp_remains_rejected_by_native_forest_helper(self) -> None:
        for value in (0, False):
            consumer = self.consumer(mimo=True, dp=value)
            with self.subTest(dp=value), self.assertRaises(ValueError):
                self.multiple(consumer, logprobs=True)
