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
"""Exercise final-setup ordering and cleanup without importing GPU dependencies."""

import ast
import sys
import time
import types
import unittest
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[3]
SETUP = ROOT / "nemo_rl/algorithms/single_controller_utils/setup.py"
ADV = ROOT / "nemo_rl/algorithms/advantage_actor.py"
REASSEMBLER = ROOT / "nemo_rl/experience/rollout_reassembler_actor.py"
METRICS = ROOT / "nemo_rl/algorithms/metric_utils.py"


def extracted_factory(
    namespace: dict[str, Any], source: Path = ADV, name: str = "create_advantage_actors"
) -> Any:
    tree = ast.parse(source.read_text())
    node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name
    )
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
            str(source),
            "exec",
        ),
        namespace,
    )
    return namespace[name]


class Probe:
    def __init__(self, **changes):
        self.events = []
        self.logs = []
        self.failure = RuntimeError("primary startup failure")
        self.adv_fail_at = changes.pop("adv_fail_at", None)
        self.comm_fail = changes.pop("comm_fail", False)
        self.ready_fail = changes.pop("ready_fail", False)
        self.kill_fail = changes.pop("kill_fail", False)
        self.created = []
        self.killed = []
        self.counts = {"adv": 0}
        probe = self

        class Actor:
            def __init__(self, name):
                self.name = name
                self.__ray_ready__ = types.SimpleNamespace(remote=lambda: name)
                self.check_dependencies = types.SimpleNamespace(
                    remote=lambda: f"dependencies:{name}"
                )

        class Builder:
            def __init__(self, kind):
                self.kind = kind

            def options(self, **kwargs):
                return self

            def remote(self, *args, **kwargs):
                index = probe.counts[self.kind]
                probe.counts[self.kind] += 1
                if index == getattr(probe, self.kind + "_fail_at"):
                    raise probe.failure
                actor = Actor(f"{self.kind}{index}")
                probe.created.append(actor)
                probe.events.append(("submit", actor.name))
                return actor

        class Ray:
            @staticmethod
            def get(refs):
                probe.events.append(("wait", tuple(refs)))
                if probe.ready_fail:
                    raise probe.failure
                return [None] * len(refs)

            @staticmethod
            def put(value):
                probe.events.append(("put", value))
                return value

            @staticmethod
            def kill(actor):
                probe.killed.append(actor.name)
                if probe.kill_fail:
                    raise ValueError("cleanup failed")

        class CollectiveWeightSynchronizer:
            def init_communicator(self):
                probe.events.append(("comm", None))
                if probe.comm_fail:
                    raise probe.failure

        class OtherSynchronizer(CollectiveWeightSynchronizer):
            pass

        ns = types.SimpleNamespace
        self.config = ns(
            grpo=ns(deduplicate_multimodal_data=True),
            async_rl=ns(
                num_advantage_workers=2, generation_fleet_health=ns(refit_timeout_s=600)
            ),
            env={},
            loss_fn={},
            value_loss_fn={},
            ppo=False,
        )
        self.globals = dict(
            Any=Any,
            Optional=Optional,
            time=time,
            print=lambda *args, **kwargs: self.logs.append(" ".join(map(str, args))),
            ray=Ray,
            DataPlaneConfig=dict,
            AdvantageStageConfig=ns(
                from_master_config=lambda cfg: probe.events.append(("adv_config", None))
                or {}
            ),
            _placement_node_ids=lambda: [],
            AdvantageActor=Builder("adv"),
            NodeAffinitySchedulingStrategy=lambda **kwargs: kwargs,
        )
        self.factory = extracted_factory(self.globals)
        self.modules = {
            "nemo_rl.weight_sync.collective_weight_synchronizer": ns(
                CollectiveWeightSynchronizer=CollectiveWeightSynchronizer
            ),
            "nemo_rl.algorithms.advantage_actor": ns(
                create_advantage_actors=self.factory
            ),
        }
        self.globals.update(
            dict(
                weight_synchronizer=None,
                create_weight_synchronizer=lambda **kwargs: CollectiveWeightSynchronizer(),
                trainer=object(),
                generation=ns(),
                train_cluster=object(),
                inference_cluster=object(),
                generation_config={"backend": "vllm", "vllm_kwargs": {}},
                colocated=False,
                use_nemo_gym=True,
                processor="processor",
                master_config=self.config,
                policy_config={},
                token_capture_cfg=ns(enabled=False),
                setup_timing_metrics=ns(),
                _build_advantage_estimator=lambda cfg: object(),
                ClippedPGLossFn=lambda *args, **kwargs: object(),
                opd_module=ns(get_opd_full_config=lambda cfg: None),
                algo_cfg=ns(seq_logprob_error_threshold=None),
                _restore_adaptive_loss_state=lambda *args: None,
                save_state=object(),
                MseValueLossFn=lambda *args: object(),
                LossFunction=object,
                is_ppo_run=lambda cfg: cfg.ppo,
                dp_config={},
                should_mask_flagged_samples=lambda env: True,
            )
        )
        if changes.pop("other_transport", False):
            self.globals["create_weight_synchronizer"] = (
                lambda **kwargs: OtherSynchronizer()
            )
        if changes.pop("preexisting", False):
            self.globals["weight_synchronizer"] = CollectiveWeightSynchronizer()
        for key, value in changes.items():
            if key == "num_advantage_workers":
                self.config.async_rl.num_advantage_workers = value
            elif key == "deduplicate_multimodal_data":
                self.config.grpo.deduplicate_multimodal_data = value
            elif key == "ppo":
                self.config.ppo = value
            else:
                self.globals[key] = value

    def setup(self) -> None:
        tree = ast.parse(SETUP.read_text())
        fn = next(
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "setup_single_controller"
        )
        start = next(
            i
            for i, n in enumerate(fn.body)
            if isinstance(n, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id == "parallel_final_setup"
                for t in n.targets
            )
        )
        stop = next(
            i
            for i, n in enumerate(fn.body)
            if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "pad_id" for t in n.targets)
        )
        # Include the serial pool guard, skipping replay-buffer/finalizer setup.
        # Locate its factory call so a changed guard remains under test.
        serial_pool = next(
            n
            for n in fn.body[stop:]
            if isinstance(n, ast.If)
            and any(
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id == "create_advantage_actors"
                for call in ast.walk(n)
            )
        )
        body = [*fn.body[start:stop], serial_pool]
        with patch.dict(sys.modules, self.modules):
            exec(
                compile(
                    ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])),
                    str(SETUP),
                    "exec",
                ),
                self.globals,
            )


class FactoryTests(unittest.TestCase):
    def test_default_waits_and_false_returns_without_wait(self):
        for wait in (True, False):
            p = Probe()
            kwargs = {} if wait else {"wait_for_ready": False}
            actors = p.factory({}, {}, object(), num_workers=2, **kwargs)
            self.assertEqual(len(actors), 2)
            self.assertEqual(any(e[0] == "wait" for e in p.events), wait)

    def test_partial_submission_cleanup_catches_non_ray_error(self):
        p = Probe(adv_fail_at=1)
        with self.assertRaises(RuntimeError) as caught:
            p.factory({}, {}, object(), num_workers=2, wait_for_ready=False)
        self.assertIs(caught.exception, p.failure)
        self.assertEqual(p.killed, ["adv0"])

    def test_ready_failure_cleans_pool_and_preserves_primary(self):
        p = Probe(ready_fail=True, kill_fail=True)
        with self.assertRaises(RuntimeError) as caught:
            p.factory({}, {}, object(), num_workers=2)
        self.assertIs(caught.exception, p.failure)
        self.assertEqual(p.killed, ["adv0", "adv1"])

    def test_interrupt_during_submission_or_ready_cleans_pool(self) -> None:
        for change in ({"adv_fail_at": 1}, {"ready_fail": True}):
            with self.subTest(change=change):
                p = Probe(**change)
                p.failure = KeyboardInterrupt()
                with self.assertRaises(KeyboardInterrupt) as caught:
                    p.factory({}, {}, object(), num_workers=2)
                self.assertIs(caught.exception, p.failure)
                self.assertEqual(set(p.killed), {a.name for a in p.created})


class ReassemblerFactoryTests(unittest.TestCase):
    def run_factory(self, p: Probe) -> list[Any]:
        p.globals.update(
            RolloutReassemblerActorConfig=dict,
            ROLLOUT_REASSEMBLER_ACTOR_FQN="reassembler",
            NEMO_GYM_ACTOR_FQN="gym",
            make_actor_runtime_env=lambda fqn: {},
            RolloutReassemblerActor=p.globals["AdvantageActor"],
        )
        factory = extracted_factory(
            p.globals, REASSEMBLER, "create_rollout_reassembler_actors"
        )
        with patch.dict(
            sys.modules,
            {
                "nemo_rl.distributed.ray_actor_environment_registry": types.SimpleNamespace(
                    get_actor_python_env=lambda fqn: "same-environment"
                )
            },
        ):
            return factory({}, {}, num_workers=2)

    def test_success_waits_for_dependencies(self) -> None:
        p = Probe()
        self.assertEqual(self.run_factory(p), p.created)
        self.assertEqual(len(p.created), 2)
        self.assertEqual(
            p.events[-1], ("wait", ("dependencies:adv0", "dependencies:adv1"))
        )
        self.assertEqual(p.killed, [])

    def test_submission_or_ready_failure_cleans_partial_pool(self) -> None:
        for error in (RuntimeError("startup failed"), KeyboardInterrupt()):
            for change in ({"adv_fail_at": 1}, {"ready_fail": True}):
                with self.subTest(error=type(error).__name__, change=change):
                    p = Probe(**change, kill_fail=True)
                    p.failure = error
                    with self.assertRaises(type(error)) as caught:
                        self.run_factory(p)
                    self.assertIs(caught.exception, error)
                    self.assertEqual(set(p.killed), {a.name for a in p.created})


class SetupMetricsTests(unittest.TestCase):
    def test_overlap_flag_is_serialized_but_is_not_a_duration(self) -> None:
        node = next(
            n
            for n in ast.parse(METRICS.read_text()).body
            if isinstance(n, ast.ClassDef) and n.name == "SetupTimingMetrics"
        )
        namespace = dict(
            __name__=__name__,
            dataclass=dataclass,
            field=field,
            asdict=asdict,
            Optional=Optional,
            Any=Any,
        )
        exec(
            compile(
                ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
                str(METRICS),
                "exec",
            ),
            namespace,
        )
        metrics_type = namespace["SetupTimingMetrics"]
        self.assertNotIn(
            "parallel_final_setup_enabled", metrics_type().to_metrics_dict()
        )
        for enabled in (0.0, 1.0):
            metrics = metrics_type(parallel_final_setup_enabled=enabled)
            self.assertEqual(
                metrics.to_metrics_dict()["parallel_final_setup_enabled"], enabled
            )
        self.assertIsNone(metrics_type.phase_name("parallel_final_setup_enabled"))


if __name__ == "__main__":
    unittest.main()
