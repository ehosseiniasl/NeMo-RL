"""Standalone CPU regression for the MIMO SSA token-boundary handoff.

Runs actual batch adapter functions with tensor inputs; distributed imports are
excluded. GPU CP and SSA forward/backward remain integration-test requirements.
Usage: uv run --no-sync tests/standalone/test_mimo_logical_lengths.py [repo]
"""

import ast
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import torch

ROOT = (
    Path(sys.argv.pop(1)) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
)


def load_functions(path, names, env):
    tree = ast.parse(path.read_text())
    nodes = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert len(nodes) == len(names)
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            *nodes,
        ],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), env)


class PackedTensor:
    def __init__(self, tensor):
        self.tensor = tensor

    def as_tensor(self):
        return self.tensor


ENV = {
    "torch": torch,
    "PackedTensor": PackedTensor,
    "_MIMO_IGNORE_INDEX": -100,
    "_MIMO_SEQ_LENGTH_KEY": "input_lengths",
    "mimo_modality_token_indices": lambda *args: {},
}
load_functions(ROOT / "nemo_rl/models/megatron/data.py", {"_prepacked_boundary"}, ENV)
load_functions(
    ROOT / "nemo_rl/models/megatron/train.py",
    {"_mimo_pack_rows", "_mimo_packing_kwargs", "_mimo_language_batch"},
    ENV,
)


class LogicalLengthTests(unittest.TestCase):
    def batch(
        self, *, prepacked=True, sparse=True, logical=None, lengths=(3, 5), capacity=16
    ):
        padded = torch.tensor([0, 4, capacity], dtype=torch.int32)
        tokens = torch.tensor(
            [[11, 12, 13, 0, 21, 22, 23, 24, 25] + [0] * (capacity - 9)]
        )
        if prepacked:
            data = {
                "input_ids": tokens,
                "token_mask": torch.zeros_like(tokens),
                "sample_mask": torch.ones(1),
                "cu_seqlens": torch.tensor([[0, 3, 8]], dtype=torch.int32)
                if logical is None
                else logical,
            }
        else:
            rows = torch.tensor([[11, 12, 13, 0, 0], [21, 22, 23, 24, 25]])
            data = {
                "input_ids": rows,
                "input_lengths": torch.tensor(lengths),
                "token_mask": torch.zeros_like(rows),
                "sample_mask": torch.ones(2),
            }
        params = NS(
            cu_seqlens_q=padded, cu_seqlens_q_padded=padded, max_seqlen_q=capacity - 4
        )
        microbatch = NS(
            input_ids=tokens,
            position_ids=None,
            packed_seq_params=params,
            data_dict=data,
        )
        model = NS(
            special_token_ids={},
            partition_adapter=NS(cfg=NS(pad_packed_documents=sparse)),
        )
        result = ENV["_mimo_language_batch"](microbatch, model)
        return result, params

    def test_energon_lengths_exclude_padding_not_prompt_tokens(self):
        # All tokens have zero training loss: validity must not derive from loss_mask.
        result, params = self.batch()
        self.assertEqual(result["cu_seqlens"].tolist(), [[0, 3, 8]])
        self.assertEqual(result["cu_seqlens_padded"].tolist(), [[0, 4, 16]])
        self.assertEqual(params.cu_seqlens_q.tolist(), [0, 4, 16])
        self.assertEqual(result["max_seqlen"].item(), 12)
        self.assertEqual(result["loss_mask"].sum().item(), 0)

    def test_runtime_packing_uses_original_lengths(self):
        result, _ = self.batch(prepacked=False)
        self.assertEqual(result["cu_seqlens"].tolist(), [[0, 3, 8]])
        self.assertEqual(result["cu_seqlens_padded"].tolist(), [[0, 4, 16]])

    def test_single_source_runtime_pack(self):
        padded = torch.tensor([0, 16], dtype=torch.int32)
        tokens = torch.zeros(1, 16, dtype=torch.long)
        mb = NS(
            input_ids=tokens,
            position_ids=None,
            packed_seq_params=NS(
                cu_seqlens_q=padded, cu_seqlens_q_padded=padded, max_seqlen_q=16
            ),
            data_dict={
                "input_lengths": torch.tensor([3]),
                "token_mask": torch.zeros_like(tokens),
                "sample_mask": torch.ones(1),
            },
        )
        model = NS(
            special_token_ids={},
            partition_adapter=NS(cfg=NS(pad_packed_documents=True)),
        )
        result = ENV["_mimo_language_batch"](mb, model)
        self.assertEqual(result["cu_seqlens"].tolist(), [[0, 3]])

    def test_supported_prepacked_boundary_representations(self):
        cu = torch.tensor([0, 3, 8], dtype=torch.int64)
        for value in (cu, cu.unsqueeze(0), [cu], PackedTensor(cu)):
            with self.subTest(value=type(value)):
                result, _ = self.batch(logical=value)
                self.assertEqual(result["cu_seqlens"].tolist(), [[0, 3, 8]])
                self.assertEqual(result["cu_seqlens"].dtype, torch.int32)

    def test_dense_contract_unchanged(self):
        for prepacked in (True, False):
            result, _ = self.batch(prepacked=prepacked, sparse=False)
            self.assertEqual(result["cu_seqlens"].tolist(), [[0, 4, 16]])

    def test_capacity_padding_does_not_create_real_tokens(self):
        for capacity in (16, 128, 512):
            result, _ = self.batch(capacity=capacity)
            self.assertEqual(result["cu_seqlens"].tolist(), [[0, 3, 8]])
            self.assertEqual(result["cu_seqlens_padded"][0, -1].item(), capacity)

    def test_mismatched_source_counts_rejected(self):
        with self.assertRaisesRegex(ValueError, "same sequences"):
            self.batch(logical=torch.tensor([[0, 8]], dtype=torch.int32))


if __name__ == "__main__":
    unittest.main(verbosity=2)
