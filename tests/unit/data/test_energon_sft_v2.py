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

from __future__ import annotations

import sys
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch

# sft_dataloader imports megatron.energon and sft_worker imports megatron.core,
# both of which ship only in the `mcore` extra. importorskip must run before the
# imports below: the mcore mark is applied in pytest_collection_modifyitems,
# too late to prevent a collection error.
pytest.importorskip("megatron.energon")
pytest.importorskip("megatron.core")

pytestmark = pytest.mark.mcore

from nemo_rl.data.energon.config import (  # noqa: E402
    EnergonLoaderConfig,
    EnergonSourceConfig,
)
from nemo_rl.data.energon.mimo_image_split import EncoderShard  # noqa: E402
from nemo_rl.data.energon.sft_dataloader import (  # noqa: E402
    _identity_fingerprint,
    _loader_identity,
    _v2_topology,
    _worker_config,
    build_energon_sft_loader,
)
from nemo_rl.data_plane import KVBatchMeta  # noqa: E402
from nemo_rl.distributed.batched_data_dict import BatchedDataDict  # noqa: E402
from nemo_rl.distributed.ray_actor_environment_registry import (  # noqa: E402
    get_actor_python_env,
)
from nemo_rl.telemetry.instrumentation import TRACE_CARRIER_KWARG  # noqa: E402


def _v2_fingerprint(
    *,
    source: EnergonSourceConfig,
    loader_config: EnergonLoaderConfig,
    adapter_fingerprint: str,
    split_role: str,
    logical_rank: int,
    logical_world_size: int,
    placement_fingerprint: str,
    batch_size: int = 1,
) -> str:
    """Hash a V2 loader identity the way ``build_energon_sft_loader`` does."""
    return _identity_fingerprint(
        _loader_identity(
            source=source,
            loader_config=loader_config,
            adapter_fingerprint=adapter_fingerprint,
            split_role=split_role,
            batch_size=batch_size,
            shuffle=split_role == "train",
            topology=_v2_topology(
                loader_config=loader_config,
                placement_fingerprint=placement_fingerprint,
                logical_rank=logical_rank,
                logical_world_size=logical_world_size,
            ),
            packing_algorithm=None,
            max_sequences_per_bin=None,
            sequence_length_pad_multiple=1,
            only_unmask_final=False,
        )
    )


def test_worker_config_uses_logical_data_rank() -> None:
    worker = _worker_config(
        EnergonLoaderConfig(model_family="qwen", num_workers=3),
        logical_rank=2,
        logical_world_size=4,
    )

    assert worker.rank == 2
    assert worker.world_size == 4
    assert worker.num_workers == 3


def test_v2_fingerprint_identifies_each_logical_shard() -> None:
    source = EnergonSourceConfig(path="/dataset", split="train", virtual_epoch_length=8)
    loader = EnergonLoaderConfig(model_family="qwen")
    common = {
        "source": source,
        "loader_config": loader,
        "adapter_fingerprint": "processor",
        "split_role": "train",
        "logical_world_size": 2,
        "placement_fingerprint": "placement",
    }

    rank_zero = _v2_fingerprint(logical_rank=0, **common)
    rank_one = _v2_fingerprint(logical_rank=1, **common)

    assert rank_zero != rank_one
    assert rank_zero == _v2_fingerprint(logical_rank=0, **common)

    nemotron = loader.model_copy(update={"model_family": "nemotron"})
    assert rank_zero != _v2_fingerprint(
        logical_rank=0,
        **{**common, "loader_config": nemotron},
    )
    assert rank_zero != _v2_fingerprint(
        logical_rank=0, **{**common, "placement_fingerprint": "other-placement"}
    )


@pytest.mark.parametrize("own_images", [False, True])
def test_v2_loader_applies_cache_pool_and_gc_controls(own_images: bool) -> None:
    from megatron.energon import NoCachePool

    adapter = MagicMock(fingerprint="processor")
    task_encoder = MagicMock()
    task_encoder.cookers = [MagicMock(need_cache=True)]
    dataset = object()
    cache_pool = object()
    raw_loader = MagicMock()

    with (
        patch(
            "nemo_rl.data.energon.sft_dataloader.build_processor_adapter",
            return_value=adapter,
        ),
        patch(
            "nemo_rl.data.energon.sft_dataloader._task_encoder",
            return_value=task_encoder,
        ),
        patch(
            "nemo_rl.data.energon.sft_dataloader.get_train_dataset",
            return_value=dataset,
        ) as get_train_dataset,
        patch(
            "nemo_rl.data.energon.sft_dataloader.FileStoreCachePool",
            return_value=cache_pool,
        ) as cache_pool_type,
        patch(
            "nemo_rl.data.energon.sft_dataloader.get_savable_loader",
            return_value=raw_loader,
        ) as get_savable_loader,
    ):
        build_energon_sft_loader(
            data_config={
                "shuffle": True,
                "energon": {
                    "model_family": "qwen",
                    "cache_pool_max_gbytes": 8,
                    "cache_pool_num_workers": 3,
                    "gc_collect_every_n_steps": 1234,
                    "task_encoder": {
                        "packing": {
                            "name": "balanced_greedy_knapsack",
                            "buffer_size": 5000,
                            "options": {
                                "balanced_knapsack_delta": 5,
                            },
                        }
                    },
                },
            },
            source=EnergonSourceConfig(
                path="/dataset", split="train", virtual_epoch_length=8
            ),
            processor=MagicMock(tokenizer=MagicMock()),
            batch_size=2,
            max_sequence_length=128,
            sequence_length_pad_multiple=8,
            split_role="train",
            logical_rank=0,
            logical_world_size=1,
            placement_fingerprint="placement",
            only_unmask_final=False,
            mimo_encoder_shard=EncoderShard(0, 2, decode_only_own_images=True)
            if own_images
            else None,
        )

    used_pool = get_savable_loader.call_args.kwargs["cache_pool"]
    if own_images:
        # NoCachePool reads an image only when its owner decodes it.
        cache_pool_type.assert_not_called()
        assert isinstance(used_pool, NoCachePool)
    else:
        cache_pool_type.assert_called_once_with(
            method="raw", num_workers=3, max_cache_size_gbytes=8.0
        )
        assert used_pool is cache_pool
    assert get_train_dataset.call_args.kwargs["packing_buffer_size"] == 5000
    assert get_savable_loader.call_args.kwargs["gc_collect_every_n_steps"] == 1234


def test_sft_v2_worker_uses_megatron_worker_environment() -> None:
    assert get_actor_python_env(
        "nemo_rl.data.energon.sft_worker.SFTMegatronPolicyWorker"
    ) == get_actor_python_env(
        "nemo_rl.models.policy.workers.megatron_policy_worker.MegatronPolicyWorker"
    )


@pytest.mark.parametrize("restored", [False, True])
def test_setup_sft_dataloader_calls_current_loader_api(restored: bool) -> None:
    from nemo_rl.data.energon.sft_worker import SFTMegatronPolicyWorker

    worker_cls = SFTMegatronPolicyWorker.__ray_metadata__.modified_class
    worker = object.__new__(worker_cls)
    worker._is_replica_leader = MagicMock(return_value=True)
    worker._sft_loader = None
    worker._sft_processor = object()
    worker.mimo_runtime = None
    data_config = {
        "train": {"path": "/dataset", "split": "train", "virtual_epoch_length": 8},
        "energon": EnergonLoaderConfig(model_family="qwen"),
    }
    state = {"loader_state": "saved"} if restored else None
    with (
        patch(
            "nemo_rl.data.energon.sft_worker.build_energon_sft_loader", autospec=True
        ) as build_loader,
        patch(
            "nemo_rl.data.energon.sft_worker.parallel_state.get_data_parallel_rank",
            return_value=1,
        ),
        patch(
            "nemo_rl.data.energon.sft_worker.parallel_state.get_data_parallel_world_size",
            return_value=2,
        ),
    ):
        assert worker.setup_sft_dataloader(
            data_config=data_config,
            batch_size=2,
            max_sequence_length=128,
            placement_fingerprint="placement",
            only_unmask_final=False,
            restored_state=state,
            sequence_length_pad_multiple=8,
            single_owner=False,
        )
        build_loader.assert_called_once_with(
            data_config=data_config,
            source=data_config["train"],
            processor=worker._sft_processor,
            batch_size=2,
            max_sequence_length=128,
            split_role="train",
            logical_rank=1,
            logical_world_size=2,
            placement_fingerprint="placement",
            only_unmask_final=False,
            sequence_length_pad_multiple=8,
            mimo_role=None,
            pixel_transport_dtype=None,
            mimo_encoder_shard=None,
            encoder_media_split_frame_weight=None,
        )
        if restored:
            build_loader.return_value.load_state_dict.assert_called_once_with(state)
        else:
            build_loader.return_value.load_state_dict.assert_not_called()
    assert worker._sft_logical_rank == 1
    assert worker._sft_logical_world_size == 2


def test_train_loader_methods_run_on_the_loader_thread() -> None:
    from nemo_rl.data.energon.sft_worker import SFTMegatronPolicyWorker

    method_meta = SFTMegatronPolicyWorker.__ray_metadata__.method_meta
    assert SFTMegatronPolicyWorker._default_options["concurrency_groups"] == {
        "loader": 1
    }
    for name in (
        "load_next_sft_batch",
        "commit_sft_batch",
        "abort_sft_batch",
        "sft_dataloader_state_dict",
        "close_sft_dataloader",
    ):
        # The group Ray records, which it reads from the unwrapped method.
        assert method_meta.concurrency_group_for_methods.get(name) == "loader"


def test_load_next_sft_batch_accepts_the_trace_carrier() -> None:
    from nemo_rl.data.energon.sft_worker import SFTMegatronPolicyWorker

    # _load_envelopes sends a carrier while a span records, and Ray checks each
    # .remote() call against this recorded signature on the caller.
    signature = SFTMegatronPolicyWorker.__ray_metadata__.method_meta.signatures[
        "load_next_sft_batch"
    ]
    assert TRACE_CARRIER_KWARG in [parameter.name for parameter in signature]


def test_sft_v2_worker_defers_processor_construction() -> None:
    from nemo_rl.data.energon.sft_worker import SFTMegatronPolicyWorker
    from nemo_rl.models.policy.workers.megatron_policy_worker import (
        MegatronPolicyWorkerImpl,
    )

    worker_cls = SFTMegatronPolicyWorker.__ray_metadata__.modified_class
    with (
        patch.object(MegatronPolicyWorkerImpl, "__init__", return_value=None),
        patch("nemo_rl.algorithms.utils.get_tokenizer") as get_tokenizer,
    ):
        worker = worker_cls(
            {"tokenizer": {"use_processor": True}}, tokenizer=MagicMock()
        )

    get_tokenizer.assert_not_called()
    assert worker._sft_processor is None

    worker.cfg = {"tokenizer": {"use_processor": True}}
    with patch("nemo_rl.algorithms.utils.get_tokenizer") as get_tokenizer:
        assert worker._ensure_sft_processor() is get_tokenizer.return_value
        assert worker._ensure_sft_processor() is get_tokenizer.return_value
    get_tokenizer.assert_called_once_with(worker.cfg["tokenizer"], get_processor=True)


def test_sft_v2_worker_publishes_sequence_alignment() -> None:
    from nemo_rl.data.energon.sft_worker import SFTMegatronPolicyWorker

    worker_cls = SFTMegatronPolicyWorker.__ray_metadata__.modified_class
    worker = object.__new__(worker_cls)
    worker._sft_loader = MagicMock()
    worker._sft_loader_iterator = iter([{"message_log": []}])
    worker._sft_active_envelope = None
    worker._sft_next_envelope = None
    worker._sft_logical_rank = 0
    worker._sft_logical_world_size = 2
    worker._sft_mimo_role = None
    worker._sft_encoder_shard = None
    worker._sft_single_owner = False
    worker._sft_encoder_dp_client = None
    worker._sft_next_batch_index = 0
    worker._ld_on = False
    worker._ld_phase = None
    worker._ld_t0 = 0.0
    worker._ld_durations = {}
    worker._ld_watchdog = None
    worker.tokenizer = MagicMock(pad_token_id=0)
    worker._dp_client = MagicMock()

    prepared = BatchedDataDict(
        {
            "input_ids": torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]]),
            "input_lengths": torch.tensor([3, 2], dtype=torch.int32),
            "token_mask": torch.tensor([[0.0, 1.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0]]),
            "sample_mask": torch.ones(2),
            "source_ids": ["source-a", "source-b"],
        }
    )
    policy_fields = [key for key in prepared if key != "source_ids"]
    worker._dp_client.put_samples.return_value = KVBatchMeta(
        partition_id="sft_v2_dp0_batch0",
        task_name=None,
        sample_ids=["sft_v2_dp0_batch0_row0", "sft_v2_dp0_batch0_row1"],
        fields=policy_fields,
        sequence_lengths=[3, 2],
        extra_info={"generation": 7},
    )

    with (
        patch.dict("os.environ", {"LOCAL_RANK": "0"}),
        patch("torch.cuda.set_device"),
        patch(
            "nemo_rl.data.energon.sft_worker.prepare_sft_batch",
            return_value=prepared,
        ),
    ):
        envelope = worker.load_next_sft_batch(
            only_unmask_final=False,
            make_sequence_length_divisible_by=4,
        )

    assert envelope.meta.extra_info == {
        "generation": 7,
        "pad_to_multiple": 4,
    }
    assert envelope.source_ids == ("source-a", "source-b")
    assert envelope.field_names == tuple(policy_fields)
    assert "source_ids" not in worker._dp_client.put_samples.call_args.kwargs["fields"]
    assert worker._dp_client.put_samples.call_args.kwargs["tags"] == [
        {"source_id": "source-a"},
        {"source_id": "source-b"},
    ]
    assert set(envelope.load_phase_seconds) == {
        "iter",
        "prepare",
        "post-prepare",
        "tensordict",
        "publish",
        "publish_setup",
        "publish_register_partition",
        "publish_source_tags",
        "publish_put_samples",
        "publish_batch_metadata",
    }
    assert all(value >= 0.0 for value in envelope.load_phase_seconds.values())
    assert envelope.load_seconds >= sum(
        envelope.load_phase_seconds[phase]
        for phase in ("iter", "prepare", "post-prepare", "tensordict", "publish")
    )


@pytest.mark.parametrize("mimo", [False, True])
def test_sft_v2_non_owner_loader_lifecycle_is_a_noop(mimo: bool) -> None:
    from nemo_rl.data.energon.sft_worker import SFTMegatronPolicyWorker

    worker_cls = SFTMegatronPolicyWorker.__ray_metadata__.modified_class
    worker = object.__new__(worker_cls)
    worker._sft_loader = None
    worker._sft_loader_iterator = None
    worker._sft_active_envelope = None
    worker._sft_mimo_role = None
    worker._sft_single_owner = False
    worker.mimo_runtime = object() if mimo else None
    worker._create_balance_group = MagicMock(return_value=None)
    worker._sft_active_validation_envelope = None
    worker._is_replica_leader = MagicMock(return_value=False)
    worker._mimo_loader_role = MagicMock(return_value=None)
    worker._configure_sft_dataloader = MagicMock()

    assert (
        worker.setup_sft_dataloader(
            single_owner=False,
            data_config={},
            batch_size=1,
            max_sequence_length=8,
            placement_fingerprint="placement",
            only_unmask_final=False,
        )
        is None
    )
    worker._configure_sft_dataloader.assert_not_called()

    assert (
        worker.load_next_sft_batch(
            only_unmask_final=False,
            make_sequence_length_divisible_by=1,
        )
        is None
    )
    assert worker.sft_dataloader_state_dict() is None
    assert worker.commit_sft_batch() is None
    assert worker.abort_sft_batch() is None
    assert worker.close_sft_dataloader() is None


@pytest.mark.parametrize("rank", range(8))
@pytest.mark.parametrize("single_owner", [False, True])
def test_mimo_dp4_dp2_loader_owners_and_lanes(rank: int, single_owner: bool) -> None:
    from nemo_rl.data.energon.sft_worker import SFTMegatronPolicyWorker

    worker_cls = SFTMegatronPolicyWorker.__ray_metadata__.modified_class
    worker = object.__new__(worker_cls)
    worker._sft_loader = None
    worker._sft_encoder_dp_client = None
    worker._dp_client = MagicMock()
    encoder = rank < 4
    dp_group = MagicMock()
    dp_group.rank.return_value = rank if encoder else (rank - 4) // 2
    dp_group.size.return_value = 4 if encoder else 2
    worker.mimo_runtime = MagicMock()
    worker.mimo_runtime.active_module_name = "images" if encoder else "language"
    worker.mimo_runtime.local_pg_collection.dp = dp_group
    worker.mimo_runtime.local_pg_collection.dp_gtp_remat = None
    language_grid = worker.mimo_runtime.megatron_mimo_infra.module_to_grid_map[
        "language"
    ]
    language_grid.shape = [1, 2, 2, 1]
    language_grid.dim_names = ["tp", "cp", "dp", "pp"]
    worker.mimo_parallelism_config = MagicMock()
    worker.mimo_parallelism_config.get_parallelism.return_value.data_parallel_size = 2
    worker.mimo_parallelism_config.get_parallelism.return_value.gtp_weight_remat_size = 1
    worker._is_replica_leader = MagicMock(return_value=encoder or rank % 2 == 0)
    worker._configure_sft_dataloader = MagicMock()
    worker._create_balance_group = MagicMock(return_value=None)

    def module(dp: int, offset: int, cp: int) -> dict[str, int]:
        return {
            "tensor_model_parallel_size": 1,
            "context_parallel_size": cp,
            "pipeline_model_parallel_size": 1,
            "data_parallel_size": dp,
            "rank_offset": offset,
        }

    # The encoder loaders check their shard against the controller's placement.
    worker.cfg = {
        "megatron_cfg": {
            "mimo": {
                "parallelism": {
                    "module_parallelisms": {
                        "images": module(4, 0, 1),
                        "language": module(2, 4, 2),
                    }
                }
            }
        }
    }
    with (
        patch("torch.distributed.get_rank", return_value=rank),
        patch("torch.distributed.get_world_size", return_value=8),
    ):
        result = worker.setup_sft_dataloader(
            single_owner=single_owner,
            data_config={
                "energon": {
                    "model_family": "nemotron",
                    "task_encoder": {
                        "name": "nemotron4_multimodal",
                        "options": {"temporal_patch_size": 1},
                    },
                }
            },
            batch_size=2,
            max_sequence_length=2048,
            placement_fingerprint="test",
            only_unmask_final=False,
        )
    # Every encoder DP replica loads its lane; its shard selects its media range.
    if rank in ((0, 1, 2, 3) if single_owner else (0, 1, 2, 3, 4, 6)):
        assert result is True
        args = worker._configure_sft_dataloader.call_args.kwargs
        assert args["logical_rank"] == (rank // 2 if encoder else (rank - 4) // 2)
        assert args["logical_world_size"] == 2
        assert args["encoder_shard"] == (
            EncoderShard(index=rank % 2, count=2, decode_only_own_images=single_owner)
            if encoder
            else None
        )
        from nemo_rl.data_plane.adapters.local import LocalDataPlaneClient

        if single_owner:
            assert isinstance(worker._sft_encoder_dp_client, LocalDataPlaneClient)
            assert worker._sft_encoder_dp_client is not worker._dp_client
        else:
            assert worker._sft_encoder_dp_client is None
        assert args["mimo_role"] == ("encoder" if encoder else "language")
    else:
        assert result is None
        worker._configure_sft_dataloader.assert_not_called()


def test_own_image_decode_accepts_video_tubelets() -> None:
    from nemo_rl.data.energon.sft_worker import SFTMegatronPolicyWorker

    worker = object.__new__(SFTMegatronPolicyWorker.__ray_metadata__.modified_class)
    worker._sft_encoder_dp_client = None
    worker.mimo_runtime = MagicMock(active_module_name="images")
    worker.mimo_runtime.local_pg_collection.dp_gtp_remat = None
    worker.mimo_parallelism_config = MagicMock()
    worker.mimo_parallelism_config.get_parallelism.return_value.gtp_weight_remat_size = 1
    # 2 encoder dp ranks and 1 LLM replica: 2 encoder ranks per LLM replica.
    worker.mimo_runtime.local_pg_collection.dp.size.return_value = 2
    worker.mimo_runtime.local_pg_collection.dp.rank.return_value = 0
    grid = worker.mimo_runtime.megatron_mimo_infra.module_to_grid_map["language"]
    grid.shape, grid.dim_names = [1], ["dp"]
    worker._is_replica_leader = MagicMock(return_value=True)
    worker._create_balance_group = MagicMock(return_value=None)
    worker._check_encoder_placement = MagicMock()
    worker._configure_sft_dataloader = MagicMock()
    options = {"temporal_patch_size": 2}
    task_encoder = {"name": "nemotron4_multimodal", "options": options}
    energon = {"model_family": "nemotron", "task_encoder": task_encoder}
    assert worker.setup_sft_dataloader(
        single_owner=True,
        data_config={"energon": energon},
        batch_size=1,
        max_sequence_length=8,
        placement_fingerprint="test",
        only_unmask_final=False,
    )
    # Own-image decode assigns whole video tubelets to the encoder ranks.
    assert worker._configure_sft_dataloader.call_args.kwargs[
        "encoder_shard"
    ] == EncoderShard(index=0, count=2, decode_only_own_images=True)


@pytest.mark.parametrize("release", ["commit_sft_batch", "abort_sft_batch"])
@pytest.mark.parametrize(
    "role", ["canonical", "canonical-shard1", "encoder", "language"]
)
def test_single_owner_keeps_pixels_local_and_releases_both_views(release, role) -> None:
    from nemo_rl.data.energon.sft_worker import SFTMegatronPolicyWorker
    from nemo_rl.data.multimodal_utils import PackedTensor
    from nemo_rl.data_plane.adapters.local import (
        LocalDataPlaneClient,
        is_local_batch_meta,
    )
    from nemo_rl.data_plane.interfaces import LocalDataPlaneConfig

    worker_cls = SFTMegatronPolicyWorker.__ray_metadata__.modified_class
    worker = object.__new__(worker_cls)
    worker._sft_loader = MagicMock()
    worker._sft_loader_iterator = iter([None])
    worker._sft_active_envelope = None
    worker._sft_next_envelope = None
    worker._sft_next_batch_index = 0
    worker._sft_logical_rank = 0
    worker._sft_logical_world_size = 1
    worker._sft_mimo_role = "encoder" if role.startswith("canonical") else role
    worker._sft_single_owner = role.startswith("canonical")
    # Encoder shard 1 of a lane keeps its pixels and does not publish the language batch.
    worker._sft_encoder_shard = (
        EncoderShard(index=1, count=2) if role == "canonical-shard1" else None
    )
    worker._sft_encoder_dp_client = (
        LocalDataPlaneClient(LocalDataPlaneConfig())
        if role.startswith("canonical")
        else None
    )
    remote = worker._dp_client = MagicMock()
    if not role.startswith("canonical"):
        worker._dp_client = LocalDataPlaneClient(LocalDataPlaneConfig())
    remote.put_samples.side_effect = lambda **kw: KVBatchMeta(
        sample_ids=kw["sample_ids"],
        partition_id=kw["partition_id"],
        task_name="train",
        fields=list(kw["fields"].keys()),
        tags=kw["tags"],
    )
    worker._ld_mark = MagicMock()
    worker.tokenizer = None
    pixels = PackedTensor([torch.ones(2, 3, dtype=torch.bfloat16)], dim_to_pack=0)
    prepared = BatchedDataDict(
        {
            "input_ids": torch.tensor([[1, 2, 3, 4]]),
            "input_lengths": torch.tensor([4]),
            "sample_mask": torch.ones(1),
            "token_mask": torch.ones(1, 4),
            "pixel_values": pixels,
            "cu_seqlens": PackedTensor(
                [torch.tensor([0, 4], dtype=torch.int32)], dim_to_pack=0
            ),
        }
    )
    with patch(
        "nemo_rl.data.energon.sft_worker.prepare_sft_batch", return_value=prepared
    ):
        envelope = worker._load_next_sft_batch(
            validation=False,
            only_unmask_final=False,
            make_sequence_length_divisible_by=2,
        )
    assert is_local_batch_meta(envelope.meta)
    if role == "canonical-shard1":
        assert "_encoder1_" in envelope.meta.partition_id
        assert envelope.role_metas == {}
        remote.put_samples.assert_not_called()
        local = worker._require_dp_client().get_data(envelope.meta)
        assert "pixel_values" in local.keys()
        getattr(worker, release)()
        assert worker._sft_active_envelope is None
        remote.clear_samples.assert_not_called()
        assert not worker._sft_encoder_dp_client._partitions
        return
    if role != "canonical":
        assert envelope.role_metas == {}
        remote.put_samples.assert_not_called()
        local = worker._require_dp_client().get_data(envelope.meta)
        assert ("pixel_values" in local.keys()) == (role == "encoder")
        assert "cu_seqlens" in local.keys()
        getattr(worker, release)()
        assert worker._sft_active_envelope is None
        assert not worker._dp_client._partitions
        return
    language_meta = envelope.role_metas["language"]
    assert not is_local_batch_meta(language_meta)
    assert language_meta.partition_id == "sft_v2_train_encoder_dp0_language"
    assert language_meta.sample_ids == ["sft_v2_train_encoder_dp0_batch0_row0"]
    assert language_meta.sequence_lengths == envelope.meta.sequence_lengths
    assert language_meta.extra_info["pad_to_multiple"] == 2
    published = remote.put_samples.call_args.kwargs["fields"]
    assert "pixel_values" not in published.keys()
    assert "cu_seqlens" in published.keys()
    local = worker._require_dp_client().get_data(envelope.meta)
    assert "pixel_values" in local.keys()
    getattr(worker, release)()
    remote.clear_samples.assert_called_once_with(
        sample_ids=language_meta.sample_ids,
        partition_id=language_meta.partition_id,
    )
    assert worker._sft_active_envelope is None
    assert not worker._sft_encoder_dp_client._partitions


def _own_image_worker(batches: Iterator[BatchedDataDict]) -> Any:
    """An own-image encoder rank (1 of 2) whose loader reads ``batches``."""
    from nemo_rl.data.energon.sft_worker import SFTMegatronPolicyWorker
    from nemo_rl.data_plane.adapters.local import LocalDataPlaneClient
    from nemo_rl.data_plane.interfaces import LocalDataPlaneConfig

    worker = object.__new__(SFTMegatronPolicyWorker.__ray_metadata__.modified_class)
    worker._sft_loader = MagicMock()
    worker._sft_loader_iterator = batches
    worker._sft_active_envelope = None
    worker._sft_next_envelope = None
    worker._sft_next_batch_index = 0
    worker._sft_logical_rank, worker._sft_logical_world_size = 0, 2
    worker._sft_mimo_role, worker._sft_single_owner = "encoder", True
    worker._sft_encoder_shard = EncoderShard(1, 2, decode_only_own_images=True)
    worker._sft_encoder_dp_client = LocalDataPlaneClient(LocalDataPlaneConfig())
    worker._sft_balance_group = MagicMock()
    worker.mimo_runtime = MagicMock()
    worker._ld_mark = MagicMock()
    worker.tokenizer = MagicMock(pad_token_id=0)
    return worker


def _prepared(*lengths: int) -> BatchedDataDict:
    return BatchedDataDict(
        {
            "input_ids": torch.ones(len(lengths), max(lengths), dtype=torch.long),
            "input_lengths": torch.tensor(lengths),
            "token_mask": torch.ones(len(lengths), max(lengths)),
            "sample_mask": torch.ones(len(lengths)),
        }
    )


def test_own_image_loads_the_next_batch_beside_the_active_one(monkeypatch) -> None:
    monkeypatch.setenv("LOCAL_RANK", "3")
    worker = _own_image_worker(
        iter([_prepared(3, 2), _prepared(1, 1), _prepared(2, 2)])
    )
    load = lambda: worker.load_next_sft_batch(  # noqa: E731
        only_unmask_final=False, make_sequence_length_divisible_by=1
    )
    with (
        patch(
            "nemo_rl.data.energon.sft_worker.balance_microbatches_across_replicas",
            side_effect=lambda batch, **_: batch.select_indices([1, 0]),
        ) as balance,
        patch("torch.cuda.set_device") as set_device,
    ):
        active, ahead = load(), load()
        with pytest.raises(RuntimeError, match="Commit or abort"):
            load()
        # The loader thread starts on GPU 0 and must not use a NCCL group of a step.
        set_device.assert_called_with(3)
        assert balance.call_args.kwargs == {
            "control_group": worker._sft_balance_group,
            "data_group": worker._sft_balance_group,
            "num_encoder_ranks": 2,
            "pad_token_id": 0,
            "load_error": None,
        }
        assert active.sequence_lengths == (2, 3)
        worker.commit_sft_batch()
        assert worker._sft_active_envelope is ahead
        assert worker._sft_next_envelope is None
        with pytest.raises(RuntimeError, match="uncommitted"):
            worker.sft_dataloader_state_dict()
        load()
    worker.abort_sft_batch()
    assert worker._sft_active_envelope is worker._sft_next_envelope is None
    assert not worker._sft_encoder_dp_client._partitions


def test_own_image_read_error_joins_the_balance_then_raises() -> None:
    def failing_read() -> Iterator[BatchedDataDict]:
        raise OSError("unreadable shard")
        yield

    def balance(batch: BatchedDataDict | None, **kwargs: Any) -> BatchedDataDict:
        assert batch is None
        # The balance raises the load error after its gather.
        raise kwargs["load_error"]

    worker = _own_image_worker(failing_read())
    with (
        patch.dict("os.environ", {"LOCAL_RANK": "0"}),
        patch("torch.cuda.set_device"),
        patch(
            "nemo_rl.data.energon.sft_worker.balance_microbatches_across_replicas",
            side_effect=balance,
        ) as joined,
        pytest.raises(OSError, match="unreadable shard"),
    ):
        worker.load_next_sft_batch(
            only_unmask_final=False, make_sequence_length_divisible_by=1
        )
    joined.assert_called_once()


def test_a_lookahead_block_reads_its_updates_once(monkeypatch) -> None:
    monkeypatch.setenv("LOCAL_RANK", "0")
    worker = _own_image_worker(iter([_prepared(3, 2), _prepared(1, 1)]))
    worker.cfg = {"megatron_cfg": {"mimo": {"parallelism": {}}}}
    load = lambda updates: worker.load_next_sft_batch(  # noqa: E731
        only_unmask_final=False,
        make_sequence_length_divisible_by=1,
        lookahead_updates=updates,
    )
    with (
        patch(
            "nemo_rl.data.energon.sft_worker.balance_lookahead_block",
            side_effect=lambda batches, **_: [lambda b=b: b for b in batches[::-1]],
        ) as plan,
        patch("torch.cuda.set_device"),
    ):
        # The block reads both updates and trains them in its planned order.
        assert load(2).sequence_lengths == (1, 1)
        worker.commit_sft_batch()
        with pytest.raises(RuntimeError, match="inside a look-ahead block"):
            worker.sft_dataloader_state_dict()
        assert load(0).sequence_lengths == (3, 2)
        worker.commit_sft_batch()
    plan.assert_called_once()
    assert worker.sft_dataloader_state_dict() is worker._sft_loader.state_dict()


@pytest.mark.parametrize(
    "role,local_gtp,language_gtp,expert_gtp,has_group",
    [
        ("language", 2, 2, 1, False),
        ("encoder", 2, 2, 1, False),
        ("language", 2, 2, 1, True),
        ("language", 1, 1, 1, False),
        ("language", 1, 1, 2, False),
        ("encoder", 1, 2, 1, False),
        ("language", 1, 1, 1, True),
    ],
)
def test_mimo_loader_requires_gtp_group(
    role: str, local_gtp: int, language_gtp: int, expert_gtp: int, has_group: bool
) -> None:
    from nemo_rl.data.energon.sft_worker import SFTMegatronPolicyWorker

    worker = object.__new__(SFTMegatronPolicyWorker.__ray_metadata__.modified_class)
    worker._sft_encoder_dp_client = None
    worker._create_balance_group = MagicMock(return_value=None)
    worker._mimo_loader_role = MagicMock(return_value=role)
    worker._check_encoder_placement = MagicMock()
    worker._configure_sft_dataloader = MagicMock()
    dp = MagicMock()
    dp.rank.return_value, dp.size.return_value = 0, 2
    combined = MagicMock()
    combined.rank.return_value, combined.size.return_value = 1, 2
    active_module = "images" if role == "encoder" else "language"
    worker.mimo_runtime = SimpleNamespace(
        active_module_name=active_module,
        local_pg_collection=SimpleNamespace(
            dp=dp, dp_gtp_remat=combined if has_group else None
        ),
        megatron_mimo_infra=SimpleNamespace(
            module_to_grid_map={
                "language": SimpleNamespace(
                    shape=[language_gtp, 2 // language_gtp],
                    dim_names=["gtp_remat", "dp"],
                )
            }
        ),
    )
    worker.mimo_parallelism_config = MagicMock()
    worker.mimo_parallelism_config.get_parallelism.return_value = SimpleNamespace(
        gtp_weight_remat_size=local_gtp, expert_gtp_weight_remat_size=expert_gtp
    )
    kwargs = dict(
        single_owner=False,
        data_config={},
        batch_size=1,
        max_sequence_length=8,
        placement_fingerprint="test",
        only_unmask_final=False,
    )
    if local_gtp > 1 and not has_group:
        with pytest.raises(RuntimeError, match="requires dp_gtp_remat"):
            worker.setup_sft_dataloader(**kwargs)
        dp.rank.assert_not_called()
        worker._configure_sft_dataloader.assert_not_called()
    else:
        assert worker.setup_sft_dataloader(**kwargs) is True
        args = worker._configure_sft_dataloader.call_args.kwargs
        assert args["logical_rank"] == (1 if has_group else 0)
        assert args["logical_world_size"] == 2
    if not has_group:
        worker.mimo_parallelism_config.get_parallelism.assert_called_once_with(
            active_module
        )


@pytest.mark.parametrize("capture", [True, False])
def test_snapshot_setup_ends_context_before_iterator_and_does_not_consume(
    capture: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from megatron.energon.epathlib.metadata_snapshot import active_snapshot

    from nemo_rl.data.energon import sft_worker
    from nemo_rl.data.energon.startup_optimizations.metadata_snapshot import (
        MetadataCapture,
    )

    worker_cls = sft_worker.SFTMegatronPolicyWorker.__ray_metadata__.modified_class
    worker = object.__new__(worker_cls)
    worker.mimo_runtime = None
    worker._sft_single_owner = None
    worker._sft_loader = None
    worker._sft_loader_iterator = None
    worker._is_replica_leader = lambda: True
    worker._ensure_sft_processor = MagicMock()
    monkeypatch.setattr(sft_worker.parallel_state, "get_data_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        sft_worker.parallel_state, "get_data_parallel_world_size", lambda: 1
    )
    worker.setup_sft_dataloader_groups(single_owner=False)
    events = []
    package = MetadataCapture("id").package()
    state = {"state": "rank-specific"}

    class Loader:
        def load_state_dict(self, restored_state: dict[str, str]) -> None:
            assert restored_state == state
            assert (active_snapshot() is not None) == (not capture)
            events.append("restore")

        def __iter__(self):
            assert active_snapshot() is None
            events.append("iter")
            return self

        def __next__(self):
            pytest.fail("Snapshot setup must not consume samples or fill buffers")

    def build_loader(**kwargs: Any) -> Loader:
        assert kwargs["logical_rank"] == 0
        assert (active_snapshot() is not None) == (not capture)
        events.append("build")
        return Loader()

    monkeypatch.setattr(sft_worker, "build_energon_sft_loader", build_loader)
    result = worker.setup_sft_dataloader_snapshot(
        setup_kwargs={
            "data_config": {"train": {}},
            "batch_size": 1,
            "max_sequence_length": 128,
            "placement_fingerprint": "test",
            "only_unmask_final": False,
            "single_owner": False,
            "restored_state": state,
        },
        recipe_identity="id",
        snapshot=None if capture else package,
    )
    assert events == ["build", "restore", "iter"]
    assert (result is not None) == capture


def test_snapshot_setup_requires_collective_groups():
    from nemo_rl.data.energon.sft_worker import SFTMegatronPolicyWorker

    worker_cls = SFTMegatronPolicyWorker.__ray_metadata__.modified_class
    worker = object.__new__(worker_cls)
    worker._sft_single_owner = None
    with pytest.raises(RuntimeError, match="Collective"):
        worker.setup_sft_dataloader_snapshot(
            setup_kwargs={}, recipe_identity="id", snapshot=None
        )


def test_snapshot_group_setup_rejects_duplicates_and_ownership_mismatch() -> None:
    from nemo_rl.data.energon.sft_worker import SFTMegatronPolicyWorker

    worker_cls = SFTMegatronPolicyWorker.__ray_metadata__.modified_class
    worker = object.__new__(worker_cls)
    worker._sft_single_owner = None
    worker.mimo_runtime = object()
    worker._create_balance_group = MagicMock()
    worker.setup_sft_dataloader_groups(single_owner=True)
    with pytest.raises(RuntimeError, match="already configured"):
        worker.setup_sft_dataloader_groups(single_owner=True)
    worker._create_balance_group.assert_called_once_with(True)

    with pytest.raises(ValueError, match="ownership differs"):
        worker.setup_sft_dataloader(
            data_config={},
            batch_size=1,
            max_sequence_length=128,
            placement_fingerprint="test",
            only_unmask_final=False,
            single_owner=False,
            groups_prepared=True,
        )


def test_snapshot_setup_rejects_non_owner() -> None:
    from nemo_rl.data.energon.sft_worker import SFTMegatronPolicyWorker

    worker_cls = SFTMegatronPolicyWorker.__ray_metadata__.modified_class
    worker = object.__new__(worker_cls)
    worker.mimo_runtime = None
    worker._sft_single_owner = False
    worker._is_replica_leader = lambda: False
    worker._configure_sft_dataloader = MagicMock()
    with pytest.raises(RuntimeError, match="dispatched to a non-owner"):
        worker.setup_sft_dataloader_snapshot(
            setup_kwargs={
                "data_config": {},
                "batch_size": 1,
                "max_sequence_length": 128,
                "placement_fingerprint": "test",
                "only_unmask_final": False,
                "single_owner": False,
            },
            recipe_identity="id",
            snapshot=None,
        )
    worker._configure_sft_dataloader.assert_not_called()


def test_snapshot_preflight_fails_before_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nemo_rl.data.energon.sft_worker import SFTMegatronPolicyWorker

    worker_cls = SFTMegatronPolicyWorker.__ray_metadata__.modified_class
    worker = object.__new__(worker_cls)
    worker._sft_single_owner = False
    worker.setup_sft_dataloader = MagicMock()
    monkeypatch.setitem(
        sys.modules, "megatron.energon.epathlib.metadata_snapshot", None
    )
    with pytest.raises(RuntimeError, match="requires Megatron-Energon"):
        worker.setup_sft_dataloader_snapshot(
            setup_kwargs={}, recipe_identity="id", snapshot=None
        )
    worker.setup_sft_dataloader.assert_not_called()


def test_snapshot_options_do_not_change_checkpoint_loader_identity():
    from nemo_rl.data.energon.config import EnergonConstructionSnapshotConfig
    from nemo_rl.data.energon.sft_dataloader import _identity_loader_config

    config = EnergonLoaderConfig(model_family="qwen")
    identity = _identity_loader_config(config)
    config.construction_snapshot = EnergonConstructionSnapshotConfig(mode="auto")
    assert _identity_loader_config(config) == identity
