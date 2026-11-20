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
from contextlib import contextmanager

import pytest
import torch

from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.models.policy.workers.base_policy_worker import AbstractPolicyWorker


class _RecordingGroup:
    created: list[dict] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.initialized = False
        _RecordingGroup.created.append(kwargs)

    def init_nccl_communicator(self, **kwargs):
        self.initialized = True


@pytest.fixture
def recording_group(monkeypatch):
    _RecordingGroup.created = []
    monkeypatch.setattr(
        "nemo_rl.distributed.stateless_process_group.StatelessProcessGroup",
        _RecordingGroup,
    )
    monkeypatch.setattr(
        "nemo_rl.models.policy.workers.base_policy_worker.torch.cuda.current_device",
        lambda: 0,
    )
    return _RecordingGroup


def _init_bulk_group(worker, my_pp_stage, my_rank_in_group):
    worker.init_nccl_reshard_comm_group(
        pp_ips=["10.0.0.1"],
        pp_ports=[1234],
        pp_size=1,
        my_pp_stage=my_pp_stage,
        sub_world_size=80,
        my_rank_in_group=my_rank_in_group,
    )


def test_a_bulk_source_rank_joins_its_stage_group(recording_group):
    """A MIMO/PP rank's group rank is its offset in its stage, not its global rank."""
    worker = AbstractPolicyWorker.__new__(AbstractPolicyWorker)
    worker.rank = 70
    worker.pp_comm_group = {}

    worker.init_nccl_reshard_comm_group(
        pp_ips=["10.0.0.1", "10.0.0.2"],
        pp_ports=[1234, 5678],
        pp_size=2,
        my_pp_stage=1,
        sub_world_size=80,
        my_rank_in_group=62,
    )

    assert recording_group.created == [
        {"master_address": "10.0.0.2", "port": 5678, "rank": 62, "world_size": 80}
    ]
    assert worker.pp_comm_group[0].initialized
    assert worker.my_pp_stage == 1


def test_a_mimo_encoder_rank_joins_no_bulk_group(recording_group):
    """xferdtensor needs every member of a bulk group to send on every call."""
    worker = AbstractPolicyWorker.__new__(AbstractPolicyWorker)
    worker.rank = 70
    worker.pp_comm_group = {}

    _init_bulk_group(worker, my_pp_stage=None, my_rank_in_group=None)

    assert recording_group.created == []
    assert worker.pp_comm_group == {}
    assert worker.my_pp_stage is None


@pytest.mark.parametrize(
    ("my_pp_stage", "my_rank_in_group", "has_group"),
    [(0, None, False), (None, 3, False), (None, None, True)],
    ids=["no-rank", "no-stage", "stale-group"],
)
def test_a_half_specified_bulk_role_is_rejected(
    recording_group, my_pp_stage, my_rank_in_group, has_group
):
    worker = AbstractPolicyWorker.__new__(AbstractPolicyWorker)
    worker.rank = 70
    worker.pp_comm_group = {0: object()} if has_group else {}

    with pytest.raises(RuntimeError, match="outside the nccl_reshard bulk groups"):
        _init_bulk_group(worker, my_pp_stage, my_rank_in_group)
    assert recording_group.created == []


def test_reference_logprobs_never_replay_rollout_routes():
    """R3 routes belong to the policy; the reference forward must route live."""
    calls = []

    @contextmanager
    def use_reference_model():
        calls.append("reference_model")
        yield

    def get_logprobs(**kwargs):
        calls.append(kwargs)
        return {"logprobs": torch.zeros(1, 3)}

    worker = AbstractPolicyWorker.__new__(AbstractPolicyWorker)
    worker.use_reference_model = use_reference_model
    worker.get_logprobs = get_logprobs
    data = BatchedDataDict({"input_ids": torch.zeros(1, 3, dtype=torch.long)})

    out = worker.get_reference_policy_logprobs(data=data, micro_batch_size=2)

    assert calls == [
        "reference_model",
        {"data": data, "micro_batch_size": 2, "require_router_replay": False},
    ]
    assert torch.equal(out["reference_logprobs"], torch.zeros(1, 3))
