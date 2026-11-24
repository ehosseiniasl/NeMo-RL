"""CPU-only placement regression tests; no Ray service or GPU imports required.

Execute the production functions in isolation so this test also runs on login
nodes without the training dependency stack.
"""

import ast
import logging
import unittest
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "nemo_rl/distributed/virtual_cluster.py"


def production_namespace():
    tree = ast.parse(SOURCE.read_text())
    names = {
        "mimo_grpo_node_constraints",
        "select_segment_nodes",
        "get_ray_cluster_topology",
    }
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "RayVirtualCluster"
    )
    nodes += [
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "_get_sorted_bundle_indices"
    ]
    helpers = {
        "_mimo_gtp_sequence_shards",
        "mimo_batch_parallel_size",
        "mimo_context_parallel_size",
        "mimo_total_ranks",
        "_replica_size",
    }
    nodes += [
        n
        for n in ast.parse((ROOT / "nemo_rl/models/megatron/mimo.py").read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name in helpers
    ]
    ns = dict(
        Any=Any,
        Mapping=Mapping,
        Optional=Optional,
        logger=logging.getLogger(__name__),
        NVLINK_DOMAIN_UNKNOWN="unknown",
        NVLINK_DOMAIN_PREFIX="nvlink_domain_",
        TOPO_RANK_UNKNOWN=-1,
        TOPO_RANK_KEY="topo_rank",
        ResourceInsufficientError=RuntimeError,
    )
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), "exec"), ns)
    return ns


def geometry(encoder_first=False):
    def module(cp, dp, offset):
        return dict(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            context_parallel_size=cp,
            data_parallel_size=dp,
            rank_offset=offset,
        )

    return dict(
        parallelism=dict(
            module_parallelisms=dict(
                language=module(4, 4, 4 if encoder_first else 0),
                images=module(1, 4, 0 if encoder_first else 16),
            )
        ),
    )


class PlacementTests(unittest.TestCase):
    def setUp(self):
        self.ns = production_namespace()
        self.nodes = []
        for i in range(9):
            ip = f"10.0.0.{i}"
            resources = {
                "GPU": 4,
                f"node:{ip}": 1,
                f"node_block_{1 if i == 0 else 0}": 1,
                f"nvlink_domain_{0 if i == 0 else (1 if i <= 4 else 2)}": 1,
                "topo_rank": 10 - i,
            }
            self.nodes.append(
                dict(
                    NodeID=str(i),
                    Alive=True,
                    NodeManagerAddress=ip,
                    Resources=resources,
                )
            )
        self.ns["ray"] = SimpleNamespace(nodes=lambda: list(reversed(self.nodes)))

    def place(self, cfg=None, segment_size=4):
        return self.ns["mimo_grpo_node_constraints"](
            cfg or geometry(),
            train_nodes=5,
            generation_nodes=4,
            gpus_per_node=4,
            segment_size=segment_size,
        )

    def test_two_blocks_disjoint_segments_and_language_first(self):
        train, gen = self.place()
        self.assertEqual(train[-1], {"node:10.0.0.0": 0.001})
        train_keys = {next(iter(x)) for x in train}
        gen_keys = {next(iter(x)) for x in gen}
        self.assertFalse(train_keys & gen_keys)
        self.assertEqual(len(train_keys | gen_keys), 9)
        # Selection follows topology order, not incidental ray.nodes() order.
        self.assertEqual(
            [next(iter(x)) for x in train[:4]],
            [f"node:10.0.0.{i}" for i in [8, 7, 6, 5]],
        )

    def test_gtp_shards_preserve_language_node_span(self) -> None:
        cfg = geometry()
        cfg["parallelism"]["module_parallelisms"]["language"].update(
            data_parallel_size=1, gtp_weight_remat_size=4
        )
        self.assertEqual(self.place(cfg), self.place())

    def test_encoder_dp_must_cover_dense_gtp_lanes(self) -> None:
        cfg = geometry()
        cfg["parallelism"]["module_parallelisms"]["language"].update(
            context_parallel_size=2, data_parallel_size=1, gtp_weight_remat_size=8
        )
        with self.assertRaisesRegex(ValueError, "encoder DP"):
            self.place(cfg)

    def test_super_gtp4_placement(self) -> None:
        for cp, nodes in [(8, 28), (16, 36)]:
            with self.subTest(cp=cp, nodes=nodes):
                self.nodes = []
                for i in range(nodes):
                    ip = f"10.0.0.{i}"
                    self.nodes.append(
                        dict(
                            NodeID=str(i),
                            Alive=True,
                            NodeManagerAddress=ip,
                            Resources={
                                "GPU": 4,
                                f"node:{ip}": 1,
                                f"node_block_{0 if i < nodes - 4 else 1}": 1,
                                f"nvlink_domain_{i // cp}": 1,
                                "topo_rank": i,
                            },
                        )
                    )
                cfg = geometry()
                modules = cfg["parallelism"]["module_parallelisms"]
                modules["language"].update(
                    context_parallel_size=cp,
                    data_parallel_size=1,
                    gtp_weight_remat_size=4,
                )
                modules["images"].update(data_parallel_size=16, rank_offset=cp * 4)
                train, gen = self.ns["mimo_grpo_node_constraints"](
                    cfg,
                    train_nodes=cp + 4,
                    generation_nodes=16,
                    gpus_per_node=4,
                    segment_size=cp,
                )

                def keys(rows: list[dict[str, float]]) -> set[str]:
                    return {next(iter(row)) for row in rows}

                self.assertEqual(
                    keys(train[:cp]), {f"node:10.0.0.{i}" for i in range(cp)}
                )
                self.assertEqual(
                    keys(train[cp:]),
                    {f"node:10.0.0.{i}" for i in range(nodes - 4, nodes)},
                )
                self.assertEqual(
                    keys(gen), {f"node:10.0.0.{i}" for i in range(cp, nodes - 4)}
                )
                self.assertFalse(keys(train) & keys(gen))

    def test_expert_gtp_does_not_add_data_lanes(self) -> None:
        cfg = geometry()
        cfg["parallelism"]["module_parallelisms"]["language"].update(
            gtp_weight_remat_size=1, expert_gtp_weight_remat_size=4
        )
        self.assertEqual(self.place(cfg), self.place())

    def test_folded_gtp_sequence_shards_keep_placement(self):
        cfg = geometry()
        cfg["parallelism"]["module_parallelisms"]["language"].update(
            context_parallel_size=1,
            gtp_weight_remat_size=4,
            gtp_remat_num_sequence_shards=4,
        )
        self.assertEqual(self.place(cfg), self.place())

    def test_encoder_first_rank_offsets(self):
        for node in self.nodes:
            resources = node["Resources"]
            old = next(k for k in resources if k.startswith("node_block_"))
            del resources[old]
            resources["node_block_" + ("0" if node["NodeID"] == "0" else "1")] = 1
        train, _ = self.place(geometry(True))
        self.assertEqual(train[0], {"node:10.0.0.0": 0.001})

    def test_reversed_blocks_rejected_for_language_first(self):
        for node in self.nodes:
            resources = node["Resources"]
            old = next(k for k in resources if k.startswith("node_block_"))
            del resources[old]
            resources["node_block_" + ("0" if node["NodeID"] == "0" else "1")] = 1
        with self.assertRaisesRegex(ValueError, "sizes"):
            self.place()

    def test_missing_block_label(self):
        del self.nodes[0]["Resources"]["node_block_1"]
        with self.assertRaisesRegex(ValueError, "exactly one"):
            self.place()

    def test_invalid_block_size(self):
        self.nodes.pop()
        with self.assertRaisesRegex(ValueError, "sizes"):
            self.place()

    def test_dedicated_head_and_generation_only_block(self):
        # GPU-free Ray head without a block; block 2 holds 3 generation nodes,
        # which is not a multiple of segment 4.
        self.nodes = self.nodes[:8]
        for node in self.nodes[5:]:
            del node["Resources"]["node_block_0"]
            node["Resources"]["node_block_2"] = 1
            # Topology order 5, 6, 7 differs from the ray.nodes() order 7, 6, 5.
            node["Resources"]["topo_rank"] = int(node["NodeID"])
        head = {"CPU": 8, "ray_head": 1, "node:10.0.0.99": 1}
        self.nodes.append(dict(NodeID="99", Alive=True, Resources=head))
        place = self.ns["mimo_grpo_node_constraints"]
        kwargs = dict(train_nodes=5, gpus_per_node=4, segment_size=4)
        # Both fleets stay in topology order; the encoder block stays last.
        for segment_size in (4, None):
            with self.subTest(segment_size=segment_size):
                train, gen = place(
                    geometry(),
                    generation_nodes=3,
                    **dict(kwargs, segment_size=segment_size),
                )
                self.assertEqual(
                    [[next(iter(x)) for x in rows] for rows in (train, gen)],
                    [
                        [f"node:10.0.0.{i}" for i in ids]
                        for ids in ([4, 3, 2, 1, 0], [5, 6, 7])
                    ],
                )
        with self.assertRaisesRegex(ValueError, "sizes"):
            place(geometry(), generation_nodes=4, **kwargs)

    def test_invalid_rank_span(self):
        cfg = geometry()
        cfg["parallelism"]["module_parallelisms"]["images"]["rank_offset"] = 12
        with self.assertRaisesRegex(ValueError, "rank spans"):
            self.place(cfg)

    def test_encoder_dp_too_small(self):
        cfg = geometry()
        cfg["parallelism"]["module_parallelisms"]["language"].update(
            context_parallel_size=2, data_parallel_size=8
        )
        with self.assertRaisesRegex(ValueError, "encoder DP"):
            self.place(cfg)

    def test_segment_larger_than_fleet(self):
        with self.assertRaisesRegex(ValueError, "divisible"):
            self.place(segment_size=16)

    def test_null_segment_preserves_block_and_rank_placement(self):
        train, gen = self.place(segment_size=None)
        self.assertEqual(train[-1], {"node:10.0.0.0": 0.001})
        self.assertEqual(len(train), 5)
        self.assertEqual(len(gen), 4)
        self.assertFalse({next(iter(x)) for x in train} & {next(iter(x)) for x in gen})

    def test_fragmented_shared_pool(self):
        for node in self.nodes[1:]:
            node["Resources"] = {
                k: v
                for k, v in node["Resources"].items()
                if not k.startswith("nvlink_domain_")
            }
            node["Resources"]["nvlink_domain_" + node["NodeID"]] = 1
        with self.assertRaisesRegex(RuntimeError, "complete segments"):
            self.place()

    def test_missing_node_resource(self):
        del self.nodes[0]["Resources"]["node:10.0.0.0"]
        with self.assertRaisesRegex(ValueError, "node resource"):
            self.place()

    def test_single_controller_wires_mimo_constraints(self):
        source = ROOT / "nemo_rl/algorithms/single_controller_utils/setup.py"
        tree = ast.parse(source.read_text())
        fn = next(
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "_build_clusters"
        )
        fn.returns = None
        for arg in fn.args.args:
            arg.annotation = None
        ns = dict(self.ns)
        ns.update(
            RayVirtualCluster=lambda **kwargs: SimpleNamespace(**kwargs),
            _non_colocated_teacher_node_count=lambda _: 0,
            is_ppo_run=lambda _: False,
            dedicated_value_enabled=lambda _: False,
            get_node_block_counts=lambda: {0: 8, 1: 1},
        )
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(source), "exec"), ns)
        cfg = SimpleNamespace(
            cluster=SimpleNamespace(
                num_nodes=9,
                gpus_per_node=4,
                segment_size=4,
                master_port_range_low=1400,
                master_port_range_high=1999,
            ),
            policy={
                "megatron_cfg": {
                    "mimo": SimpleNamespace(parallelism=geometry()["parallelism"])
                },
                "generation": {
                    "backend": "vllm",
                    "colocated": {
                        "enabled": False,
                        "resources": {"num_nodes": 4, "gpus_per_node": 4},
                    },
                },
            },
        )
        train, gen, _, _ = ns["_build_clusters"](cfg)
        expected_train, expected_gen = self.place()
        self.assertEqual(train.node_resource_constraints, expected_train)
        self.assertEqual(gen.node_resource_constraints, expected_gen)
        self.assertIsNone(train.segment_size)
        self.assertIsNone(gen.segment_size)
        # Ray beside a judge component has one block, which does not encode
        # separate encoder/language fleets. Preserve ordinary placement.
        cfg.cluster.segment_size = None
        for counts in ({}, {0: 9}):
            with self.subTest(node_blocks=counts):
                ns["get_node_block_counts"] = lambda: counts
                train, gen, _, _ = ns["_build_clusters"](cfg)
                self.assertIsNone(train.node_resource_constraints)
                self.assertIsNone(gen.node_resource_constraints)
                self.assertEqual(train.bundle_ct_per_node_list, [4] * 5)
                self.assertEqual(gen.bundle_ct_per_node_list, [4] * 4)
        cfg.policy["megatron_cfg"] = {}
        cfg.cluster.segment_size = None
        train, gen, _, _ = ns["_build_clusters"](cfg)
        self.assertIsNone(train.node_resource_constraints)
        self.assertIsNone(gen.node_resource_constraints)

    def test_explicit_node_order_survives_topology_sort(self):
        train, _ = self.place()
        cluster = SimpleNamespace(
            _node_placement_groups=[object()],
            use_gpus=True,
            segment_size=None,
            num_gpus_per_node=4,
            node_resource_constraints=train,
            _bundle_ct_per_node_list=[4] * 5,
        )
        # The encoder appears first in physical topology, but must remain last.
        physical_order = list(range(16, 20)) + list(range(16))
        self.ns["get_reordered_bundle"] = lambda *a, **kw: (
            physical_order.copy(),
            [],
            ["d"] * 20,
        )
        self.assertEqual(
            self.ns["_get_sorted_bundle_indices"](cluster), list(range(20))
        )
        cluster.node_resource_constraints = None
        self.assertEqual(self.ns["_get_sorted_bundle_indices"](cluster), physical_order)


if __name__ == "__main__":
    unittest.main()
