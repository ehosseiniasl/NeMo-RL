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

"""Colocated Energon loader extension for Megatron policy workers."""

from __future__ import annotations

import datetime
import os
import threading
import time
from dataclasses import replace
from typing import Any, Callable, Mapping, Optional

import ray
import torch
from megatron.core import parallel_state
from megatron.core.models.mimo.config.role import MIMO_LANGUAGE_MODULE_KEY

from nemo_rl.algorithms.sft import prepare_sft_batch
from nemo_rl.data.energon.config import EnergonLoaderConfig
from nemo_rl.data.energon.mimo_batch import MIMORole, mimo_data_plane_batch
from nemo_rl.data.energon.mimo_image_split import EncoderShard, encoder_shard_for_rank
from nemo_rl.data.energon.mimo_microbatch_balance import (
    balance_lookahead_block,
    balance_microbatches_across_replicas,
)
from nemo_rl.data.energon.sft_dataloader import (
    EnergonSFTDataLoader,
    _set_nvdataset_cache_dir,
    build_energon_sft_loader,
)
from nemo_rl.data.energon.sft_types import StepEnvelope
from nemo_rl.data.energon.startup_optimizations.metadata_snapshot import (
    ConstructionSnapshot,
    MetadataCapture,
    load_replay_api,
    replay_metadata,
)
from nemo_rl.data.energon.topology import build_mimo_data_loader_placement
from nemo_rl.data_plane.adapters.local import (
    LocalDataPlaneClient,
    local_batch_to_tensordict,
)
from nemo_rl.data_plane.codec import packed_batch_to_wire
from nemo_rl.data_plane.interfaces import DataPlaneClient, LocalDataPlaneConfig
from nemo_rl.data_plane.schema import MICRO_BATCH_INDICES, MICRO_BATCH_LENGTHS
from nemo_rl.data_plane.worker_mixin import OrderedTrainStepMixin
from nemo_rl.models.megatron.mimo import resolve_mimo_sft_config
from nemo_rl.models.policy.utils import get_runtime_env_for_policy_worker
from nemo_rl.models.policy.workers.megatron_policy_worker import (
    MegatronPolicyWorkerImpl,
)
from nemo_rl.telemetry.instrumentation import (
    accepts_trace_context,
    managed_span,
    umbrella_span,
)
from nemo_rl.telemetry.span_groups import RLSpanGroup

# Span attributes on rl.sft_v2.build_loader: which logical loader shard this
# is, out of how many, and whether it resumed from a checkpoint.
ENERGON_RANK_ATTR = "rl.energon.rank"
ENERGON_WORLD_SIZE_ATTR = "rl.energon.world_size"
ENERGON_RESTORED_ATTR = "rl.energon.restored"


@ray.remote(
    runtime_env=get_runtime_env_for_policy_worker("megatron_policy_worker"),
    # The train-loader methods run on this thread, beside a training step.
    concurrency_groups={"loader": 1},
)  # pragma: no cover
class SFTMegatronPolicyWorker(OrderedTrainStepMixin, MegatronPolicyWorkerImpl):
    """Megatron policy worker with an Energon loader on each DP owner."""

    def __init__(self, *args: Any, processor: Any = None, **kwargs: Any) -> None:
        self._sft_processor = processor
        self._sft_loader: Optional[EnergonSFTDataLoader] = None
        self._sft_loader_iterator: Any = None
        self._sft_active_envelope: Optional[StepEnvelope] = None
        # The batch loaded while the active one trains.
        self._sft_next_envelope: Optional[StepEnvelope] = None
        self._sft_next_batch_index = 0
        self._sft_validation_loader: Optional[EnergonSFTDataLoader] = None
        self._sft_validation_iterator: Any = None
        self._sft_active_validation_envelope: Optional[StepEnvelope] = None
        self._sft_next_validation_batch_index = 0
        self._sft_logical_rank: Optional[int] = None
        self._sft_logical_world_size: Optional[int] = None
        self._sft_mimo_role: MIMORole | None = None
        self._sft_encoder_shard: EncoderShard | None = None
        self._sft_single_owner: bool | None = None
        self._sft_encoder_dp_client: DataPlaneClient | None = None
        # Own-image decode only: the gloo group of the micro-batch balance.
        self._sft_balance_group: torch.distributed.ProcessGroup | None = None
        # The updates of the look-ahead block that are not loaded yet.
        self._sft_block: list[Callable[[], Any]] = []
        self._ld_on = os.environ.get("NRL_LOADDIAG") == "1"
        self._ld_phase: Optional[str] = None
        self._ld_t0 = time.monotonic()
        self._ld_durations: dict[str, float] = {}
        self._ld_watchdog: Optional[threading.Thread] = None
        super().__init__(*args, **kwargs)

    def _require_dp_client(self) -> DataPlaneClient:
        """Use local pixels on encoder owners; keep their TQ client for language."""
        if self._sft_encoder_dp_client is not None:
            return self._sft_encoder_dp_client
        return super()._require_dp_client()

    @accepts_trace_context
    def setup_sft_dataloader_groups(self, *, single_owner: bool) -> None:
        """Create groups on all ranks before any serialized construction RPC."""
        if self._sft_single_owner is not None:
            raise RuntimeError("SFT dataloader groups are already configured.")
        if self.mimo_runtime is not None:
            self._sft_balance_group = self._create_balance_group(single_owner)
        self._sft_single_owner = single_owner

    @accepts_trace_context
    def verify_sft_dataloader_snapshot(
        self, *, snapshot: ConstructionSnapshot, nvdataset_cache_dir: str | None
    ) -> None:
        """Verify a provided snapshot using the loader's storage settings."""
        if nvdataset_cache_dir is not None:
            _set_nvdataset_cache_dir(nvdataset_cache_dir)
        snapshot.verify_inputs()

    @accepts_trace_context
    def setup_sft_dataloader_snapshot(
        self,
        *,
        setup_kwargs: dict[str, Any],
        recipe_identity: str,
        snapshot: ConstructionSnapshot | None,
    ) -> ConstructionSnapshot | None:
        """Construct one owner's loader, capturing or replaying metadata in memory."""
        if self._sft_single_owner is None:
            raise RuntimeError("Collective dataloader group setup must finish first.")
        capture = None
        if snapshot is None:
            load_replay_api()
            capture = MetadataCapture(recipe_identity, allow_partial=True)
            context = capture.activate()
        else:
            if snapshot.recipe_identity != recipe_identity:
                raise ValueError("Construction snapshot recipe identity mismatch.")
            context = replay_metadata(snapshot)
        with context:
            result = self.setup_sft_dataloader(
                **setup_kwargs, defer_iterator=True, groups_prepared=True
            )
            if result is not True:
                raise RuntimeError(
                    "Snapshot construction was dispatched to a non-owner."
                )
        # Exit capture/replay before iterator creation or worker startup.
        assert self._sft_loader is not None
        self._sft_loader_iterator = iter(self._sft_loader)
        return capture.package() if capture is not None else None

    @accepts_trace_context
    def setup_sft_dataloader(
        self,
        *,
        data_config: Mapping[str, Any],
        batch_size: int,
        max_sequence_length: int,
        sequence_length_pad_multiple: int = 1,
        placement_fingerprint: str,
        only_unmask_final: bool,
        single_owner: bool,
        restored_state: Optional[dict[str, Any]] = None,
        defer_iterator: bool = False,
        groups_prepared: bool = False,
    ) -> bool | None:
        """Build one native V2 loader when this rank is a placement owner.

        With ``groups_prepared`` enabled, ``single_owner`` must match the value used
        by ``setup_sft_dataloader_groups``. With ``defer_iterator`` enabled, the
        caller creates the iterator after the capture or replay context exits.
        """
        if groups_prepared:
            if self._sft_single_owner != single_owner:
                raise ValueError("SFT loader ownership differs from group setup.")
        else:
            self._sft_single_owner = single_owner
            if self.mimo_runtime is not None:
                self._sft_balance_group = self._create_balance_group(single_owner)
        mimo_runtime = self.mimo_runtime
        encoder_shard = None
        if mimo_runtime is None:
            if not self._is_replica_leader():
                if restored_state is not None:
                    raise ValueError("A non-owner rank received SFT loader state.")
                return None
            logical_rank = parallel_state.get_data_parallel_rank()
            logical_world_size = parallel_state.get_data_parallel_world_size()
            mimo_role = None
        else:
            mimo_role = self._mimo_loader_role()
            if mimo_role is None:
                if restored_state is not None:
                    raise ValueError("A non-owner rank received SFT loader state.")
                return None
            language_grid = mimo_runtime.megatron_mimo_infra.module_to_grid_map[
                MIMO_LANGUAGE_MODULE_KEY
            ]
            logical_world_size = language_grid.shape[
                language_grid.dim_names.index("dp")
            ]
            if "gtp_remat" in language_grid.dim_names:
                logical_world_size *= language_grid.shape[
                    language_grid.dim_names.index("gtp_remat")
                ]
            groups = mimo_runtime.local_pg_collection
            dp_group = groups.dp_gtp_remat
            if dp_group is None:
                local_parallelism = self.mimo_parallelism_config.get_parallelism(
                    mimo_runtime.active_module_name
                )
                if local_parallelism.gtp_weight_remat_size > 1:
                    raise RuntimeError(
                        "MIMO SFT requires dp_gtp_remat for a module with GTP > 1: "
                        f"{mimo_runtime.active_module_name}. Refusing to fall back "
                        "to DP-only loader ranks."
                    )
                dp_group = groups.dp
            logical_rank = dp_group.rank()
            if mimo_role == "encoder":
                # The lane's encoder ranks share its stream; each keeps one
                # media range of every pack.
                encoder_shard, logical_rank = encoder_shard_for_rank(
                    dp_rank=logical_rank,
                    dp_size=dp_group.size(),
                    language_dp_size=logical_world_size,
                )
                # With a single owner, each encoder rank instead decodes only its own
                # images (Nemotron4 only). It assigns whole video tubelets.
                if single_owner and encoder_shard.count > 1:
                    task_encoder = EnergonLoaderConfig.model_validate(
                        data_config["energon"]
                    ).task_encoder
                    if task_encoder.name == "nemotron4_multimodal":
                        encoder_shard = replace(
                            encoder_shard, decode_only_own_images=True
                        )
                self._check_encoder_placement(
                    lane=logical_rank, shard=encoder_shard, single_owner=single_owner
                )

        if single_owner and self._sft_encoder_dp_client is None:
            self._sft_encoder_dp_client = LocalDataPlaneClient(LocalDataPlaneConfig())

        self._configure_sft_dataloader(
            data_config=data_config,
            batch_size=batch_size,
            max_sequence_length=max_sequence_length,
            sequence_length_pad_multiple=sequence_length_pad_multiple,
            placement_fingerprint=placement_fingerprint,
            only_unmask_final=only_unmask_final,
            logical_rank=logical_rank,
            logical_world_size=logical_world_size,
            restored_state=restored_state,
            mimo_role=mimo_role,
            encoder_shard=encoder_shard,
            defer_iterator=defer_iterator,
        )
        return True

    def _configure_sft_dataloader(
        self,
        *,
        data_config: Mapping[str, Any],
        batch_size: int,
        max_sequence_length: int,
        sequence_length_pad_multiple: int = 1,
        placement_fingerprint: str,
        only_unmask_final: bool,
        logical_rank: int,
        logical_world_size: int,
        restored_state: Optional[dict[str, Any]],
        mimo_role: MIMORole | None,
        encoder_shard: EncoderShard | None = None,
        defer_iterator: bool = False,
    ) -> None:
        """Configure the existing V2 Energon loader for one logical owner."""
        if self._sft_loader is not None:
            raise RuntimeError("The SFT Energon loader is already configured.")
        processor = self._ensure_sft_processor()

        def _field(obj: Any, key: str) -> Any:
            if obj is None:
                return None
            if isinstance(obj, Mapping):
                return obj.get(key)
            return getattr(obj, key, None)

        task_encoder_config = _field(_field(data_config, "energon"), "task_encoder")
        packing = _field(task_encoder_config, "packing")
        if packing is not None:
            if self.mimo_runtime is None:
                cp_size = parallel_state.get_context_parallel_world_size()
            else:
                language_grid = (
                    self.mimo_runtime.megatron_mimo_infra.module_to_grid_map[
                        MIMO_LANGUAGE_MODULE_KEY
                    ]
                )
                cp_size = language_grid.shape[language_grid.dim_names.index("cp")]
            pad_multiple = sequence_length_pad_multiple
            if cp_size > 1 and pad_multiple % (2 * cp_size):
                raise ValueError(
                    "Energon packing sequence_length_pad_multiple "
                    f"({pad_multiple}) must be divisible by 2 * "
                    f"context_parallel_size ({2 * cp_size})."
                )

        # Annotated dict[str, Any]: pyrefly checks a splatted dict's value type
        # against each named parameter, and anything narrower cannot bind ``tracer``.
        attributes: dict[str, Any] = {
            ENERGON_RANK_ATTR: logical_rank,
            ENERGON_WORLD_SIZE_ATTR: logical_world_size,
            ENERGON_RESTORED_ATTR: restored_state is not None,
        }
        # Builds the loader object. iter() only creates energon's generator, so
        # the worker subprocesses fork on the first read_batch, not here.
        with umbrella_span(RLSpanGroup.U_SETUP, "rl.sft_v2.build_loader", **attributes):
            self._sft_loader = build_energon_sft_loader(
                data_config=data_config,
                source=data_config["train"],
                processor=processor,
                batch_size=batch_size,
                max_sequence_length=max_sequence_length,
                sequence_length_pad_multiple=sequence_length_pad_multiple,
                split_role="train",
                logical_rank=logical_rank,
                logical_world_size=logical_world_size,
                placement_fingerprint=placement_fingerprint,
                only_unmask_final=only_unmask_final,
                mimo_role=mimo_role,
                pixel_transport_dtype=(
                    self.dtype
                    if mimo_role is not None
                    and _field(task_encoder_config, "name") == "nemotron4_multimodal"
                    else None
                ),
                mimo_encoder_shard=encoder_shard,
                encoder_media_split_frame_weight=(
                    self._encoder_media_split_frame_weight()
                    if encoder_shard is not None
                    else None
                ),
            )
            if restored_state is not None:
                self._sft_loader.load_state_dict(restored_state)
            if not defer_iterator:
                self._sft_loader_iterator = iter(self._sft_loader)
        self._sft_logical_rank = logical_rank
        self._sft_logical_world_size = logical_world_size
        self._sft_mimo_role = mimo_role
        self._sft_encoder_shard = encoder_shard

    def _create_balance_group(
        self, single_owner: bool
    ) -> Optional[torch.distributed.ProcessGroup]:
        """Return the gloo group of the micro-batch balance (reports and packs).

        The loader thread must not touch a NCCL group of the step, and gloo needs no
        warm-up collective before point-to-point (NCCL did, through PyTorch's lazy
        communicator init).

        Every rank creates the groups, so that torch's group count stays the same
        on all ranks. A rank that is not an encoder rank gets ``None``.
        """
        if not single_owner:
            return None
        grids = self.mimo_runtime.megatron_mimo_infra.module_to_grid_map
        language_grid = grids[MIMO_LANGUAGE_MODULE_KEY]
        (encoder_grid,) = [
            grid for name, grid in grids.items() if name != MIMO_LANGUAGE_MODULE_KEY
        ]
        replicas = language_grid.shape[language_grid.dim_names.index("dp")]
        encoder_dp = encoder_grid.shape[encoder_grid.dim_names.index("dp")]
        if encoder_dp // replicas < 2:
            return None
        # Energon's watchdog stops a read after 60 s: 4 min + 1 min per read before
        # the gather is enough for a slow rank, and short when a rank died or
        # failed outside the gather.
        mimo_config = resolve_mimo_sft_config(self.cfg)
        assert mimo_config is not None
        group, _ = torch.distributed.new_subgroups_by_enumeration(
            encoder_grid.get_rank_enum(["dp", "cp"]),
            timeout=datetime.timedelta(
                minutes=4 + mimo_config.lookahead_balance_updates
            ),
            backend="gloo",
        )
        if not isinstance(group, torch.distributed.ProcessGroup):
            return None
        return group

    def _mimo_loader_role(self) -> MIMORole | None:
        """Return this rank's loader role, or ``None`` for TP/CP/PP replicas."""
        if self.mimo_runtime is None:
            raise RuntimeError("MIMO SFT data setup requires a MIMO model runtime.")
        if not self._is_replica_leader():
            return None
        active_module = self.mimo_runtime.active_module_name
        if active_module == MIMO_LANGUAGE_MODULE_KEY:
            return None if self._sft_single_owner else "language"
        # Every encoder DP replica loads; its shard selects its media range.
        return "encoder"

    def _check_encoder_placement(
        self, *, lane: int, shard: EncoderShard, single_owner: bool
    ) -> None:
        """Require the controller's loader copy for this rank to be this lane and shard.

        The controller places encoder DP rank ``d`` at
        ``rank_offset + d * replica_size``; the controller's accounting and
        language delivery trust that placement. Fail at setup if the process
        groups order the encoder ranks differently.
        """
        mimo_config = resolve_mimo_sft_config(self.cfg)
        if mimo_config is None:
            raise RuntimeError("MIMO SFT data setup requires policy.megatron_cfg.mimo.")
        plan = build_mimo_data_loader_placement(
            mimo_config.parallelism,
            world_size=torch.distributed.get_world_size(),
            single_owner=single_owner,
        )
        rank = torch.distributed.get_rank()
        copies = [copy for copy in plan.copies if copy.owner_rank == rank]
        if len(copies) != 1 or (
            copies[0].role,
            copies[0].logical_rank,
            copies[0].encoder_shard,
        ) != ("encoder", lane, shard.index):
            raise RuntimeError(
                f"Encoder rank {rank} computed lane {lane} shard {shard.index}, but "
                f"the loader placement assigns {copies}. The encoder DP ranks are "
                "not in the order of their global ranks."
            )

    def _sft_partition_role(self) -> str:
        """Name this loader's data-plane partitions apart from the lane's others."""
        if self._sft_mimo_role is None:
            return ""
        role = f"_{self._sft_mimo_role}"
        if self._sft_encoder_shard is not None and self._sft_encoder_shard.count > 1:
            role += str(self._sft_encoder_shard.index)
        return role

    def _sft_publishes_language_batch(self) -> bool:
        """With single-owner loading, encoder shard 0 publishes the language batch."""
        return bool(self._sft_single_owner) and (
            self._sft_encoder_shard is None or self._sft_encoder_shard.index == 0
        )

    def _encoder_media_split_frame_weight(self) -> int:
        mimo_config = resolve_mimo_sft_config(self.cfg)
        if mimo_config is None:
            raise RuntimeError(
                "The MIMO media split requires policy.megatron_cfg.mimo."
            )
        return mimo_config.encoder_media_split_frame_weight

    @accepts_trace_context
    def setup_sft_validation_dataloader(
        self,
        *,
        data_config: Mapping[str, Any],
        batch_size: int,
        max_sequence_length: int,
        sequence_length_pad_multiple: int = 1,
        placement_fingerprint: str,
        only_unmask_final: bool,
    ) -> bool:
        """Build the validation loader on this DP replica's leader."""
        if not self._is_replica_leader():
            return False
        if self._sft_validation_loader is not None:
            raise RuntimeError("The SFT validation loader is already configured.")
        if self._sft_processor is None:
            raise RuntimeError("Configure the SFT train loader before validation.")
        source = data_config.get("validation")
        if source is None:
            raise ValueError("SFT validation requires data.validation.")
        if self._sft_logical_rank is None or self._sft_logical_world_size is None:
            raise RuntimeError("The SFT logical loader identity is missing.")
        if self._sft_encoder_shard is not None and self._sft_encoder_shard.count > 1:
            # Validation loaders do not split media: every encoder rank of the
            # lane would encode all media of each pack.
            raise NotImplementedError(
                "MIMO validation with encoder DP > language DP is not supported."
            )
        self._sft_validation_loader = build_energon_sft_loader(
            data_config=data_config,
            source=source,
            processor=self._sft_processor,
            batch_size=batch_size,
            max_sequence_length=max_sequence_length,
            sequence_length_pad_multiple=sequence_length_pad_multiple,
            split_role="validation",
            logical_rank=self._sft_logical_rank,
            logical_world_size=self._sft_logical_world_size,
            placement_fingerprint=placement_fingerprint,
            only_unmask_final=only_unmask_final,
            mimo_role=self._sft_mimo_role,
            pixel_transport_dtype=(
                self.dtype
                if self._sft_mimo_role is not None
                and EnergonLoaderConfig.model_validate(
                    data_config["energon"]
                ).task_encoder.name
                == "nemotron4_multimodal"
                else None
            ),
        )
        self._sft_validation_iterator = iter(self._sft_validation_loader)
        return True

    def reset_sft_validation_dataloader(self) -> None:
        """Rewind validation so repeated evaluations cover the same split."""
        if self._sft_validation_loader is None:
            raise RuntimeError("The SFT validation loader is not configured.")
        if self._sft_active_validation_envelope is not None:
            raise RuntimeError("Cannot rewind with an active validation batch.")
        self._sft_validation_iterator = iter(self._sft_validation_loader)

    def _ld_mark(self, phase: str) -> None:
        """Close the previous load phase and enter ``phase``."""
        now = time.monotonic()
        previous = self._ld_phase
        elapsed = now - self._ld_t0
        if previous is not None:
            # Summed: a look-ahead block start reads several batches.
            self._ld_durations[previous] = (
                self._ld_durations.get(previous, 0.0) + elapsed
            )
            if self._ld_on:
                print(
                    "[LOADDIAG] batch=%d %s done in %.3fs -> %s"
                    % (self._sft_next_batch_index, previous, elapsed, phase),
                    flush=True,
                )
        self._ld_phase = None if phase == "idle" else phase
        self._ld_t0 = now
        if self._ld_on and self._ld_watchdog is None:
            self._ld_watchdog = threading.Thread(
                target=self._ld_watch,
                name="sft-loaddiag",
                daemon=True,
            )
            self._ld_watchdog.start()

    def _ld_watch(self) -> None:
        """Print the in-flight phase every 15 seconds after a 30-second stall."""
        while True:
            time.sleep(15)
            phase = self._ld_phase
            if phase is None:
                continue
            elapsed = time.monotonic() - self._ld_t0
            if elapsed < 30:
                continue
            try:
                process_ids = os.listdir("/proc")
            except OSError:
                workers = -1
            else:
                workers = 0
                for process_id in process_ids:
                    if not process_id.isdigit():
                        continue
                    try:
                        with open(
                            f"/proc/{process_id}/comm",
                            encoding="utf-8",
                            errors="ignore",
                        ) as stream:
                            command = stream.read()
                    except OSError:
                        continue
                    if "pt_data_worker" in command:
                        workers += 1
            print(
                "[LOADDIAG] STUCK batch=%d phase=%s elapsed=%.0fs data_workers=%d"
                % (self._sft_next_batch_index, phase, elapsed, workers),
                flush=True,
            )

    # Outermost: Ray reads the concurrency group from the unwrapped method.
    @accepts_trace_context
    @ray.method(concurrency_group="loader")
    def load_next_sft_batch(
        self,
        *,
        only_unmask_final: bool,
        make_sequence_length_divisible_by: int,
        lookahead_updates: int = 1,
    ) -> StepEnvelope | None:
        """Load, prepare, and publish one batch into this process's local store.

        ``lookahead_updates`` > 1 reads that many updates and plans them as one
        block (own-image decode only); 0 takes the block's next update.
        """
        if self._sft_loader is None:
            return None
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))  # thread starts on GPU 0
        envelope = self._load_next_sft_batch(
            validation=False,
            only_unmask_final=only_unmask_final,
            make_sequence_length_divisible_by=make_sequence_length_divisible_by,
            lookahead_updates=lookahead_updates,
        )
        assert envelope is not None
        return envelope

    def load_next_sft_validation_batch(
        self,
        *,
        only_unmask_final: bool,
        make_sequence_length_divisible_by: int,
    ) -> Optional[StepEnvelope]:
        """Load one validation batch, returning ``None`` at split exhaustion."""
        return self._load_next_sft_batch(
            validation=True,
            only_unmask_final=only_unmask_final,
            make_sequence_length_divisible_by=make_sequence_length_divisible_by,
        )

    def _load_next_sft_batch(
        self,
        *,
        validation: bool,
        only_unmask_final: bool,
        make_sequence_length_divisible_by: int,
        lookahead_updates: int = 1,
    ) -> Optional[StepEnvelope]:
        loader = self._sft_validation_loader if validation else self._sft_loader
        iterator = (
            self._sft_validation_iterator if validation else self._sft_loader_iterator
        )
        last_slot = (
            self._sft_active_validation_envelope
            if validation
            else self._sft_next_envelope
        )
        if loader is None or iterator is None:
            raise RuntimeError("The SFT Energon loader is not configured on this rank.")
        if last_slot is not None:
            raise RuntimeError(
                "Commit or abort the active SFT batch before loading again: this "
                "owner has no free batch slot."
            )
        logical_rank = self._sft_logical_rank
        logical_world_size = self._sft_logical_world_size
        if logical_rank is None or logical_world_size is None:
            raise RuntimeError("The SFT logical loader identity is missing.")

        started = time.monotonic()
        self._ld_durations = {}
        self._ld_phase = None
        self._ld_t0 = started
        self._ld_mark("iter")
        shard = self._sft_encoder_shard
        # Own-image train loads balance the micro-batches across LLM replicas.
        balance = not validation and shard is not None and shard.decode_only_own_images
        if lookahead_updates != 1 and not balance:
            raise ValueError("lookahead_balance_updates > 1 needs own-image decode.")
        prepared, load_error, loaded = None, None, []
        try:
            # A look-ahead block start reads all its batches, a planned update none.
            for read in range(lookahead_updates):
                if read:
                    self._ld_mark("iter")
                with managed_span(RLSpanGroup.DATA_PROCESSING, "rl.sft_v2.read_batch"):
                    # restart when one epoch is exhausted
                    try:
                        batch = next(iterator)
                    except StopIteration:
                        if validation:
                            return None
                        iterator = self._sft_loader_iterator = iter(loader)
                        batch = next(iterator)
                self._ld_mark("prepare")
                with managed_span(
                    RLSpanGroup.DATA_PROCESSING, "rl.sft_v2.prepare_batch"
                ):
                    prepared = prepare_sft_batch(
                        batch,
                        tokenizer=self.tokenizer,
                        only_unmask_final=only_unmask_final,
                        make_sequence_length_divisible_by=make_sequence_length_divisible_by,
                    )
                loaded.append(prepared)
        except Exception as error:
            if not balance:
                raise
            # The balance raises it after its gather, so no rank waits until timeout.
            load_error = error
        if balance and lookahead_updates != 1:
            assert shard is not None and self._sft_balance_group is not None
            if lookahead_updates:
                self._ld_mark("lookahead_plan")
                mimo_config = resolve_mimo_sft_config(self.cfg)
                assert mimo_config is not None
                self._sft_block = balance_lookahead_block(
                    loaded,
                    group=self._sft_balance_group,
                    num_encoder_ranks=shard.count,
                    pad_token_id=self.tokenizer.pad_token_id,
                    attention_tokens=mimo_config.lookahead_attention_tokens,
                    encoder_tokens=mimo_config.lookahead_encoder_tokens,
                    load_error=load_error,
                )
            self._ld_mark("balance_microbatches")
            prepared = self._sft_block.pop(0)()
        elif balance:
            assert shard is not None and self._sft_balance_group is not None
            self._ld_mark("balance_microbatches")
            prepared = balance_microbatches_across_replicas(
                prepared,
                control_group=self._sft_balance_group,
                # Gloo: this thread must not use a NCCL group of the step.
                data_group=self._sft_balance_group,
                num_encoder_ranks=shard.count,
                pad_token_id=self.tokenizer.pad_token_id,
                load_error=load_error,
            )
        assert prepared is not None
        self._ld_mark("post-prepare")
        batch_size = prepared.size
        source_ids = self._source_ids(prepared, batch_size=batch_size)
        batch_index = (
            self._sft_next_validation_batch_index
            if validation
            else self._sft_next_batch_index
        )
        split = "val" if validation else "train"
        role = self._sft_partition_role()
        prefix = f"sft_v2_{split}{role}_dp{self._sft_logical_rank}"
        partition_id = f"{prefix}_batch{batch_index}"
        sample_ids = [f"{partition_id}_row{row}" for row in range(batch_size)]
        # Source IDs are controller metadata carried by the envelope and tags.
        # Policy workers do not consume them, and replica broadcasts reject
        # Python containers to keep bulk payloads off the object collective.
        policy_batch = {
            key: value
            for key, value in (
                mimo_data_plane_batch(prepared, role=self._sft_mimo_role)
                if self._sft_mimo_role is not None
                else prepared
            ).items()
            if key not in {"source_ids", "sample_keys"}
        }
        self._ld_mark("tensordict")
        fields = local_batch_to_tensordict(policy_batch, batch_size=batch_size)
        publish_language = self._sft_publishes_language_batch()
        if publish_language:
            language_fields, language_wire_tags = packed_batch_to_wire(
                mimo_data_plane_batch(policy_batch, role="language"),
                batch_size=batch_size,
            )

        self._ld_mark("publish")
        publish_phase_started = time.monotonic()
        field_names = list(fields.keys())
        client = self._require_dp_client()
        publish_setup = time.monotonic() - publish_phase_started

        publish_phase_started = time.monotonic()
        client.register_partition(
            partition_id=partition_id,
            fields=field_names,
            num_samples=batch_size,
            consumer_tasks=["train"],
        )
        publish_register_partition = time.monotonic() - publish_phase_started

        publish_phase_started = time.monotonic()
        tags = self._source_tags(prepared, batch_size=batch_size)
        publish_source_tags = time.monotonic() - publish_phase_started

        publish_phase_started = time.monotonic()
        published_meta = client.put_samples(
            sample_ids=sample_ids,
            partition_id=partition_id,
            fields=fields,
            tags=tags,
        )
        publish_put_samples = time.monotonic() - publish_phase_started

        role_metas = {}
        if publish_language:
            language_client = super()._require_dp_client()
            # One partition per replica, so the TQ schema warm-up runs only once.
            language_partition = f"{prefix}_language"
            publish_phase_started = time.monotonic()
            language_client.register_partition(
                partition_id=language_partition,
                fields=list(language_fields.keys()),
                num_samples=batch_size,
                consumer_tasks=["train"],
            )
            publish_register_partition += time.monotonic() - publish_phase_started
            publish_phase_started = time.monotonic()
            language_tags = [dict(tag) for tag in tags]
            if language_wire_tags is not None:
                for tag, geometry in zip(
                    language_tags, language_wire_tags, strict=True
                ):
                    tag.update(geometry)
            publish_source_tags += time.monotonic() - publish_phase_started
            publish_phase_started = time.monotonic()
            role_metas["language"] = language_client.put_samples(
                sample_ids=sample_ids,
                partition_id=language_partition,
                fields=language_fields,
                tags=language_tags,
            )
            publish_put_samples += time.monotonic() - publish_phase_started

        publish_phase_started = time.monotonic()
        lengths_tensor = prepared["input_lengths"]
        lengths = tuple(int(value) for value in lengths_tensor.tolist())
        sample_mask = prepared["sample_mask"]
        valid_tokens = int(
            (sample_mask.unsqueeze(-1) * prepared["token_mask"][:, 1:]).sum().item()
        )
        batch_extra_info: dict[str, Any] = {}
        if "cu_seqlens" in prepared:
            batch_extra_info[MICRO_BATCH_INDICES] = [
                [[index, index + 1] for index in range(batch_size)]
            ]
            batch_extra_info[MICRO_BATCH_LENGTHS] = [list(lengths)]
        if make_sequence_length_divisible_by > 1:
            batch_extra_info["pad_to_multiple"] = int(make_sequence_length_divisible_by)
        role_metas = {
            role: replace(
                meta,
                task_name="train",
                sequence_lengths=list(lengths),
                extra_info={**meta.extra_info, **batch_extra_info},
            )
            for role, meta in role_metas.items()
        }
        publish_batch_metadata = time.monotonic() - publish_phase_started
        self._ld_mark("idle")
        self._ld_durations.update(
            {
                "publish_setup": publish_setup,
                "publish_register_partition": publish_register_partition,
                "publish_source_tags": publish_source_tags,
                "publish_put_samples": publish_put_samples,
                "publish_batch_metadata": publish_batch_metadata,
            }
        )
        envelope = StepEnvelope(
            meta=replace(
                published_meta,
                task_name="train",
                sequence_lengths=list(lengths),
                extra_info={**published_meta.extra_info, **batch_extra_info},
            ),
            logical_rank=logical_rank,
            logical_world_size=logical_world_size,
            source_ids=source_ids,
            field_names=tuple(field_names),
            sequence_lengths=lengths,
            # The controller waits for the whole call, including publishing.
            load_seconds=time.monotonic() - started,
            valid_tokens=valid_tokens,
            load_phase_seconds=dict(self._ld_durations),
            mimo_role=self._sft_mimo_role,
            role_metas=role_metas,
        )
        if validation:
            self._sft_active_validation_envelope = envelope
            self._sft_next_validation_batch_index += 1
        elif self._sft_active_envelope is None:
            self._sft_active_envelope = envelope
            self._sft_next_batch_index += 1
        else:
            self._sft_next_envelope = envelope
            self._sft_next_batch_index += 1
        return envelope

    @accepts_trace_context
    @ray.method(concurrency_group="loader")
    def commit_sft_batch(self) -> None:
        """Release the active process-local batch after a successful step."""
        if self._sft_loader is None:
            if self._sft_active_envelope is not None:
                raise RuntimeError("SFT loader state is inconsistent on this rank.")
            return
        envelope = self._require_active_envelope()
        self._require_dp_client().clear_samples(
            sample_ids=envelope.meta.sample_ids,
            partition_id=envelope.meta.partition_id,
        )
        if envelope.role_metas:
            language_meta = envelope.role_metas["language"]
            super()._require_dp_client().clear_samples(
                sample_ids=language_meta.sample_ids,
                partition_id=language_meta.partition_id,
            )
        self._sft_active_envelope = self._sft_next_envelope
        self._sft_next_envelope = None

    @accepts_trace_context
    @ray.method(concurrency_group="loader")
    def abort_sft_batch(self) -> None:
        """Release the active and next batches after a failed policy step."""
        while self._sft_active_envelope is not None:
            self.commit_sft_batch()

    def commit_sft_validation_batch(self) -> None:
        """Release the active validation batch after evaluation."""
        envelope = self._sft_active_validation_envelope
        if envelope is None:
            raise RuntimeError("There is no active SFT validation batch to commit.")
        self._require_dp_client().clear_samples(
            sample_ids=envelope.meta.sample_ids,
            partition_id=envelope.meta.partition_id,
        )
        self._sft_active_validation_envelope = None

    def abort_sft_validation_batch(self) -> None:
        """Release the active validation batch after failed evaluation."""
        if self._sft_active_validation_envelope is not None:
            self.commit_sft_validation_batch()

    @accepts_trace_context
    @ray.method(concurrency_group="loader")
    def sft_dataloader_state_dict(self) -> dict[str, Any] | None:
        """Capture this logical loader state after its batch is committed."""
        if self._sft_loader is None:
            return None
        if self._sft_active_envelope is not None:
            raise RuntimeError("Cannot checkpoint an uncommitted SFT batch.")
        if self._sft_block:
            raise RuntimeError("Cannot checkpoint inside a look-ahead block.")
        return self._sft_loader.state_dict()

    @accepts_trace_context
    @ray.method(concurrency_group="loader")
    def close_sft_dataloader(self) -> None:
        """Clear local batch state and release the loader reference."""
        self.abort_sft_batch()
        self.abort_sft_validation_batch()
        self._sft_block = []
        self._sft_loader_iterator = None
        self._sft_loader = None
        self._sft_validation_iterator = None
        self._sft_validation_loader = None
        self._sft_mimo_role = None

    def _require_active_envelope(self) -> StepEnvelope:
        if self._sft_active_envelope is None:
            raise RuntimeError("There is no active SFT batch to commit.")
        return self._sft_active_envelope

    def _ensure_sft_processor(self) -> Any:
        """Construct the trust-remote-code processor inside the Ray actor."""
        if self._sft_processor is not None:
            return self._sft_processor
        # Dynamic transformers modules cannot be pickled reliably across the
        # driver/actor boundary, so mirror the normal SPMD construction here.
        tok_cfg = (self.cfg or {}).get("tokenizer")
        if tok_cfg is None:
            raise ValueError(
                "SFTv2 requires a multimodal processor on policy workers, and "
                "policy.tokenizer was not available to build one locally."
            )
        # The processor helper imports optional training dependencies.
        from nemo_rl.algorithms.utils import get_tokenizer

        self._sft_processor = get_tokenizer(tok_cfg, get_processor=True)
        return self._sft_processor

    @staticmethod
    def _source_ids(batch: Mapping[str, Any], *, batch_size: int) -> tuple[str, ...]:
        for key in ("source_ids", "sample_keys"):
            values = batch.get(key)
            if isinstance(values, (list, tuple)) and len(values) == batch_size:
                return tuple(
                    str(source_id)
                    for value in values
                    for source_id in (
                        value if isinstance(value, (list, tuple)) else [value]
                    )
                )
        return tuple(f"unknown:{row}" for row in range(batch_size))

    @staticmethod
    def _source_tags(
        batch: Mapping[str, Any], *, batch_size: int
    ) -> list[dict[str, Any]]:
        values = batch.get("source_ids")
        if not isinstance(values, (list, tuple)) or len(values) != batch_size:
            return [{"source_id": f"unknown:{row}"} for row in range(batch_size)]
        return [
            (
                {"source_ids": [str(source_id) for source_id in value]}
                if isinstance(value, (list, tuple))
                else {"source_id": str(value)}
            )
            for value in values
        ]


__all__ = ["SFTMegatronPolicyWorker", "StepEnvelope"]
