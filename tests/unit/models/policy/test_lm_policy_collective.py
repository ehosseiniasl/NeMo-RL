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

import pytest

from nemo_rl.models.megatron.mimo import MIMOSFTConfig
from nemo_rl.models.policy.lm_policy import Policy
from nemo_rl.models.policy.workers.base_policy_worker import AbstractPolicyWorker


@pytest.mark.parametrize("method", ["sync_params_before_refit", "collect_manual_gc"])
def test_policy_waits_for_all_workers(monkeypatch, method):
    calls = []
    waited_for = []

    class WorkerGroup:
        def run_all_workers_single_data(self, method_name, **kwargs):
            calls.append((method_name, kwargs))
            return ["future"]

    monkeypatch.setattr("nemo_rl.models.policy.lm_policy.ray.get", waited_for.append)
    policy = Policy.__new__(Policy)
    policy.worker_group = WorkerGroup()

    getattr(policy, method)()

    assert calls == [(method, {})]
    assert waited_for == [["future"]]


def _mimo_policy(monkeypatch, worker_results):
    calls = []

    class WorkerGroup:
        def run_all_workers_single_data(self, method_name, **kwargs):
            calls.append((method_name, kwargs))
            return worker_results

    monkeypatch.setattr(
        "nemo_rl.models.policy.lm_policy.ray.get", lambda futures: futures
    )
    policy = Policy.__new__(Policy)
    policy.worker_group = WorkerGroup()
    policy.mimo_config = MIMOSFTConfig(
        parallelism={"module_parallelisms": {"language": {}, "images": {}}}
    )
    return policy, calls


def test_mimo_language_ranks_come_from_the_workers(monkeypatch):
    policy, calls = _mimo_policy(monkeypatch, [range(0, 64)] * 3)

    assert policy.mimo_language_ranks() == range(0, 64)
    assert calls == [("mimo_language_ranks", {})]


def test_mimo_language_ranks_reject_workers_that_disagree(monkeypatch):
    policy, _ = _mimo_policy(monkeypatch, [range(0, 64), range(8, 72)])

    with pytest.raises(RuntimeError, match="disagree on the MIMO language ranks"):
        policy.mimo_language_ranks()


@pytest.mark.parametrize(
    ("misc_modules", "accepted"),
    [
        (["language", "images"], True),
        (["images", "language"], False),
        (["language"], False),
    ],
    ids=["merged", "encoder-at-rank-0", "encoder-misc-missing"],
)
def test_mimo_nccl_reshard_plan_comes_from_a_language_rank_with_merged_misc(
    monkeypatch, misc_modules, accepted
):
    """Generation receives rank 0's plan, so it must be the language module's."""
    plan = {"layer_names": [], "misc_meta": {}, "mimo_misc_modules": misc_modules}
    policy, _ = _mimo_policy(monkeypatch, [plan, {}])

    if accepted:
        assert policy.prepare_nccl_reshard_refit_info({}, {}, 64, 8) is plan
    else:
        with pytest.raises(RuntimeError, match="rank 0 to host the language module"):
            policy.prepare_nccl_reshard_refit_info({}, {}, 64, 8)


@pytest.mark.parametrize(
    ("allow", "enabled", "manual_gc", "colocated", "after_refit", "accepted"),
    [
        pytest.param(True, True, True, False, True, True, id="valid-trainer"),
        pytest.param(False, True, True, False, True, False, id="not-allowed"),
        pytest.param(True, False, True, False, True, False, id="megatron-disabled"),
        pytest.param(True, True, False, False, True, False, id="manual-gc-disabled"),
        pytest.param(True, True, True, None, True, False, id="no-generation"),
        pytest.param(True, True, True, True, True, False, id="colocated"),
        pytest.param(False, True, True, False, False, True, id="option-false"),
        pytest.param(False, True, True, False, None, True, id="option-unset"),
    ],
)
def test_manual_gc_after_refit_guard(
    monkeypatch: pytest.MonkeyPatch,
    allow: bool,
    enabled: bool,
    manual_gc: bool,
    colocated: bool | None,
    after_refit: bool | None,
    accepted: bool,
) -> None:
    class PastGuard(Exception):
        pass

    def next_validator(_config: dict) -> None:
        raise PastGuard

    monkeypatch.setattr(
        "nemo_rl.models.policy.lm_policy.validate_lora_refit_policy_config",
        next_validator,
    )
    megatron_cfg = {"enabled": enabled, "manual_gc": manual_gc}
    if after_refit is not None:
        megatron_cfg["manual_gc_after_refit"] = after_refit
    with pytest.raises(
        PastGuard if accepted else ValueError,
        match=None if accepted else "manual_gc_after_refit requires",
    ):
        Policy(
            cluster=None,
            tokenizer=None,
            config={
                "megatron_cfg": megatron_cfg,
                "generation": (
                    None if colocated is None else {"colocated": {"enabled": colocated}}
                ),
            },
            allow_manual_gc_after_refit=allow,
        )


def _poll_policy(monkeypatch, worker_results):
    calls = []

    class WorkerGroup:
        def run_all_workers_single_data(self, method_name, **kwargs):
            calls.append((method_name, kwargs))
            return worker_results

    monkeypatch.setattr(
        "nemo_rl.models.policy.lm_policy.ray.get", lambda futures: futures
    )
    policy = Policy.__new__(Policy)
    policy.worker_group = WorkerGroup()
    return policy, calls


def test_policy_poll_async_save_returns_the_workers_shared_answer(monkeypatch):
    for answer in (True, False):
        policy, calls = _poll_policy(monkeypatch, [answer, answer, answer])
        assert policy.poll_async_save() is answer
        assert calls == [("poll_async_save", {})]


def test_policy_poll_async_save_rejects_disagreeing_workers(monkeypatch):
    policy, _ = _poll_policy(monkeypatch, [True, False])
    with pytest.raises(RuntimeError, match="disagree"):
        policy.poll_async_save()


def test_policy_forwards_nccl_peer_to_workers():
    calls = []

    class WorkerGroup:
        def run_all_workers_single_data(self, method_name, **kwargs):
            calls.append((method_name, kwargs))
            return ["future"]

        def shutdown(self, **_kwargs):
            pass

    policy = Policy.__new__(Policy)
    policy.worker_group = WorkerGroup()

    futures = policy.init_collective(
        "127.0.0.1",
        1234,
        4,
        train_world_size=2,
        nccl_peer="vllm",
    )

    assert futures == ["future"]
    assert calls == [
        (
            "init_collective",
            {
                "ip": "127.0.0.1",
                "port": 1234,
                "world_size": 4,
                "train_world_size": 2,
                "rank_offset": 0,
                "nccl_peer": "vllm",
            },
        )
    ]


def test_policy_forwards_rank_offset_to_workers():
    """Megatron M-to-N generation ranks join the group after the training ranks."""
    calls = []

    class WorkerGroup:
        def run_all_workers_single_data(self, method_name, **kwargs):
            calls.append((method_name, kwargs))
            return ["future"]

        def shutdown(self, **_kwargs):
            pass

    policy = Policy.__new__(Policy)
    policy.worker_group = WorkerGroup()

    policy.init_collective(
        "127.0.0.1",
        1234,
        6,
        train_world_size=4,
        rank_offset=4,
        nccl_peer="nemo",
    )

    assert calls == [
        (
            "init_collective",
            {
                "ip": "127.0.0.1",
                "port": 1234,
                "world_size": 6,
                "train_world_size": 4,
                "rank_offset": 4,
                "nccl_peer": "nemo",
            },
        )
    ]


def test_policy_worker_offsets_its_rank_in_the_collective(monkeypatch):
    """A non-zero rank_offset shifts the worker's rank within the shared group."""
    calls = []

    class ProcessGroup:
        def __init__(self, **kwargs):
            calls.append(("create", kwargs))

        def init_nccl_communicator(self, **kwargs):
            calls.append(("init", kwargs))

    monkeypatch.setattr(
        "nemo_rl.distributed.stateless_process_group.StatelessProcessGroup",
        ProcessGroup,
    )
    monkeypatch.setattr(
        "nemo_rl.models.policy.workers.base_policy_worker.torch.cuda.current_device",
        lambda: 0,
    )

    worker = AbstractPolicyWorker.__new__(AbstractPolicyWorker)
    worker.rank = 1
    worker.init_collective(
        "127.0.0.1",
        1234,
        6,
        train_world_size=4,
        rank_offset=4,
    )

    assert calls[0] == (
        "create",
        {
            "master_address": "127.0.0.1",
            "port": 1234,
            "rank": 5,
            "world_size": 6,
        },
    )


def test_policy_forwards_final_checkpoint_marker_to_automodel(monkeypatch):
    calls = []

    class WorkerGroup:
        def run_all_workers_single_data(self, method_name, **kwargs):
            calls.append((method_name, kwargs))
            return ["future"]

        def shutdown(self, **_kwargs):
            pass

    monkeypatch.setattr(
        "nemo_rl.models.policy.lm_policy.ray.get", lambda futures: futures
    )
    policy = Policy.__new__(Policy)
    policy.cfg = {"automodel_cfg": {"enabled": True}}
    policy.worker_group = WorkerGroup()

    policy.save_checkpoint(
        weights_path="checkpoint/weights",
        is_final_checkpoint=True,
    )

    assert calls == [
        (
            "save_checkpoint",
            {
                "weights_path": "checkpoint/weights",
                "optimizer_path": None,
                "tokenizer_path": None,
                "is_final_checkpoint": True,
            },
        )
    ]


def test_policy_uses_megatron_save_path_when_automodel_is_disabled(monkeypatch):
    calls = []

    class WorkerGroup:
        def run_all_workers_single_data(self, method_name, **kwargs):
            calls.append((method_name, kwargs))
            return ["future"]

    monkeypatch.setattr(
        "nemo_rl.models.policy.lm_policy.ray.get", lambda futures: futures
    )
    policy = Policy.__new__(Policy)
    policy.cfg = {
        # Disabled Automodel settings must not select the Automodel save path.
        "automodel_cfg": {"enabled": False},
        "megatron_cfg": {"enabled": True},
    }
    policy.worker_group = WorkerGroup()

    policy.save_checkpoint(
        weights_path="checkpoint/weights",
        is_final_checkpoint=False,
    )

    assert calls == [
        (
            "save_checkpoint",
            {
                "weights_path": "checkpoint/weights",
                "optimizer_path": None,
                "tokenizer_path": None,
            },
        )
    ]


def test_policy_worker_initializes_requested_nccl_peer(monkeypatch):
    calls = []

    class ProcessGroup:
        def __init__(self, **kwargs):
            calls.append(("create", kwargs))

        def init_nccl_communicator(self, **kwargs):
            calls.append(("init", kwargs))

    monkeypatch.setattr(
        "nemo_rl.distributed.stateless_process_group.StatelessProcessGroup",
        ProcessGroup,
    )
    monkeypatch.setattr(
        "nemo_rl.models.policy.workers.base_policy_worker.torch.cuda.current_device",
        lambda: 3,
    )

    worker = AbstractPolicyWorker.__new__(AbstractPolicyWorker)
    worker.rank = 1
    worker.init_collective(
        "127.0.0.1",
        1234,
        4,
        train_world_size=2,
        nccl_peer="vllm",
    )

    assert calls == [
        (
            "create",
            {
                "master_address": "127.0.0.1",
                "port": 1234,
                "rank": 1,
                "world_size": 4,
            },
        ),
        ("init", {"device": 3, "peer": "vllm"}),
    ]


def test_policy_forwards_packed_collective_options_to_workers():
    calls = []

    class WorkerGroup:
        def run_all_workers_single_data(self, method_name, **kwargs):
            calls.append((method_name, kwargs))
            return ["future"]

        def shutdown(self, **_kwargs):
            pass

    policy = Policy.__new__(Policy)
    policy.worker_group = WorkerGroup()

    futures = policy.broadcast_weights_for_collective(
        kv_scales={"k_scale": 1.25},
        buffer_size_bytes=1024**3,
        num_buffers=2,
    )

    assert futures == ["future"]
    assert calls == [
        (
            "broadcast_weights_for_collective",
            {
                "kv_scales": {"k_scale": 1.25},
                # Forwarded unconditionally alongside the packing options, and asserted
                # here because this test pins the exact kwarg set: every worker has to
                # accept all of it, and one that does not fails at the Ray boundary
                # rather than anywhere near its own signature.
                "refit_timeout_s": None,
                "buffer_size_bytes": 1024**3,
                "num_buffers": 2,
                "use_legacy_packing": False,
            },
        )
    ]
