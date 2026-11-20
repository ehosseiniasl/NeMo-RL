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

"""SFT v2 check: the NM4 encoder's tubelet size T equals the task encoder's T."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from omegaconf import OmegaConf

from nemo_rl.algorithms import sft_v2
from nemo_rl.algorithms.sft_v2 import MasterConfig, setup_sft_v2
from nemo_rl.data_plane.interfaces import LocalDataPlaneConfig
from nemo_rl.models.megatron import nm4_video_temporal_compression as nm4
from nemo_rl.models.megatron.nm4_video_temporal_compression import (
    VideoTemporalCompressionConfig,
    check_sft_v2_video_temporal_patch_size,
    resolve_video_temporal_compression,
)
from nemo_rl.utils.checkpoint import CheckpointingConfig
from nemo_rl.utils.config import load_config, register_omegaconf_resolvers

_REPO = Path(__file__).parents[3]
_MIMO_CONFIGS = _REPO / "examples/configs/sft_v2_tests/mimo"


def _hf_model(tmp_path: Path, **config: Any) -> str:
    model = tmp_path / "hf"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps({"model_type": "nemotron4", **config})
    )
    return str(model)


def _validate_video_temporal_patch_size(master: Any) -> None:
    """The one call setup_sft_v2 makes."""
    check_sft_v2_video_temporal_patch_size(
        master.policy, master.data["energon"].task_encoder
    )


def _master(
    model_name: str,
    *,
    data_t: int | None,
    encoder: str = "nemotron4_multimodal",
    video_tc: dict[str, Any] | None = None,
    model_overrides: dict[str, Any] | None = None,
    pretrained: dict[str, Any] | None = None,
    mimo: bool = True,
) -> SimpleNamespace:
    options = {} if data_t is None else {"temporal_patch_size": data_t}
    megatron_cfg: dict[str, Any] = {"enabled": True, "model_overrides": model_overrides}
    if mimo:
        megatron_cfg["mimo"] = {"parallelism": {}}
        if video_tc is not None:
            megatron_cfg["mimo"]["video_temporal_compression"] = video_tc
    policy: dict[str, Any] = {
        "model_name": model_name,
        "megatron_cfg": megatron_cfg,
        "pretrained_checkpoint": pretrained,
    }
    return SimpleNamespace(
        data={
            "energon": SimpleNamespace(
                task_encoder=SimpleNamespace(name=encoder, options=options)
            )
        },
        policy=policy,
    )


def test_t1_without_block_passes(tmp_path: Path) -> None:
    _validate_video_temporal_patch_size(_master(_hf_model(tmp_path), data_t=1))


def test_data_t2_without_block_fails(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="tubelets of 1, .*temporal_patch_size=2"):
        _validate_video_temporal_patch_size(_master(_hf_model(tmp_path), data_t=2))


def test_unset_data_option_defaults_to_t2_and_fails(tmp_path: Path) -> None:
    """The task encoder default (T=2) differs from the model default (T=1)."""
    with pytest.raises(ValueError, match="defaults to 2"):
        _validate_video_temporal_patch_size(_master(_hf_model(tmp_path), data_t=None))


def test_block_matching_data_passes_without_reading_the_checkpoint() -> None:
    master = _master(
        "/does/not/exist",
        data_t=2,
        video_tc={"temporal_patch_size": 2, "init_missing_video_embedder": True},
    )
    _validate_video_temporal_patch_size(master)


def test_block_disagreeing_with_data_fails() -> None:
    master = _master("/does/not/exist", data_t=1, video_tc={"temporal_patch_size": 2})
    with pytest.raises(ValueError, match="tubelets of 2, .*temporal_patch_size=1"):
        _validate_video_temporal_patch_size(master)


def test_parsed_block_is_accepted() -> None:
    master = _master(
        "/does/not/exist",
        data_t=2,
        video_tc=VideoTemporalCompressionConfig(temporal_patch_size=2),
    )
    _validate_video_temporal_patch_size(master)


def test_t2_hf_export_without_block_passes(tmp_path: Path) -> None:
    model = _hf_model(tmp_path, video_temporal_patch_size=2)
    _validate_video_temporal_patch_size(_master(model, data_t=2))
    with pytest.raises(ValueError, match="tubelets of 2"):
        _validate_video_temporal_patch_size(_master(model, data_t=1))


@pytest.mark.parametrize(
    "name,value",
    [
        ("video_temporal_patch_size", 2),
        ("temporal_ckpt_compat", True),
    ],
)
@pytest.mark.parametrize("encoder", ["nemotron4_multimodal", "generic_sft"])
def test_model_overrides_cannot_set_the_video_fields(
    name: str, value: Any, encoder: str
) -> None:
    """model_overrides do not reach the HF import bridge, so only the block may set them."""
    master = _master(
        "/does/not/exist",
        data_t=2,
        encoder=encoder,
        video_tc={"temporal_patch_size": 2},
        model_overrides={"hidden_size": 8, name: value},
    )
    with pytest.raises(
        ValueError, match="policy.megatron_cfg.mimo.video_temporal_compression"
    ):
        _validate_video_temporal_patch_size(master)


@pytest.mark.parametrize("layout", ["iter_dir", "tracker", "scan"])
@pytest.mark.parametrize("ckpt_t", [None, 2])
def test_megatron_checkpoint_t_comes_from_run_config(
    tmp_path: Path, layout: str, ckpt_t: int | None
) -> None:
    iter_dir = tmp_path / "ckpt" / "iter_0000020"
    iter_dir.mkdir(parents=True)
    (tmp_path / "ckpt" / "iter_0000010").mkdir()
    lines = ["model:", "  standard_provider:", "    hidden_size: 8"]
    if ckpt_t is not None:
        lines.append(f"    video_temporal_patch_size: {ckpt_t}")
    (iter_dir / "run_config.yaml").write_text("\n".join(lines) + "\n")
    path = iter_dir if layout == "iter_dir" else tmp_path / "ckpt"
    if layout == "tracker":
        (tmp_path / "ckpt" / "latest_checkpointed_iteration.txt").write_text("20\n")
    pretrained = {"format": "megatron_bridge", "path": str(path)}
    expected_t = ckpt_t or 1

    _validate_video_temporal_patch_size(
        _master("/does/not/exist", data_t=expected_t, pretrained=pretrained)
    )
    with pytest.raises(ValueError, match="must match"):
        _validate_video_temporal_patch_size(
            _master("/does/not/exist", data_t=3 - expected_t, pretrained=pretrained)
        )


def test_unreadable_hf_config_fails(tmp_path: Path) -> None:
    model = tmp_path / "hf"
    model.mkdir()
    (model / "config.json").write_text("{not json")
    with pytest.raises(ValueError, match="Could not read the HF config"):
        _validate_video_temporal_patch_size(_master(str(model), data_t=1))


def test_other_task_encoders_are_not_checked() -> None:
    master = _master("/does/not/exist", data_t=2, encoder="generic_sft")
    _validate_video_temporal_patch_size(master)
    master = _master(
        "/does/not/exist",
        data_t=2,
        encoder="generic_sft",
        video_tc={"temporal_patch_size": 1},
    )
    _validate_video_temporal_patch_size(master)


@pytest.mark.parametrize("encoder", ["nemotron_multimodal", "generic_sft"])
def test_t2_block_requires_the_nm4_task_encoder(encoder: str) -> None:
    """Only the NM4 task encoder counts vision tokens per tubelet."""
    master = _master(
        "/does/not/exist",
        data_t=2,
        encoder=encoder,
        video_tc={"temporal_patch_size": 2, "init_missing_video_embedder": True},
    )
    with pytest.raises(ValueError, match="task_encoder.name=nemotron4_multimodal"):
        _validate_video_temporal_patch_size(master)


@pytest.mark.parametrize("error", [OSError, ImportError, RuntimeError])
def test_failing_remote_config_code_propagates(error: type[Exception]) -> None:
    """AutoConfig errors reach the user as they are, not as a T mismatch."""
    with patch("transformers.AutoConfig.from_pretrained", side_effect=error("boom")):
        with pytest.raises(error, match="boom"):
            _validate_video_temporal_patch_size(_master("org/remote-model", data_t=1))


def test_megatron_checkpoint_without_run_config_fails(tmp_path: Path) -> None:
    """The driver reports a pretrained_checkpoint it cannot read, not T=1."""
    pretrained = {"format": "megatron_bridge", "path": str(tmp_path)}
    with pytest.raises(FileNotFoundError, match="has no run_config.yaml"):
        _validate_video_temporal_patch_size(
            _master("/does/not/exist", data_t=1, pretrained=pretrained)
        )


def test_setup_runs_the_check_before_building_the_cluster(tmp_path: Path) -> None:
    master = _master(_hf_model(tmp_path), data_t=2, mimo=False)
    master.sft = SimpleNamespace(seed=0)
    master.data["backend"] = "energon"
    master.data_plane = LocalDataPlaneConfig()
    master.checkpointing = CheckpointingConfig.model_construct()
    with patch.object(sft_v2, "RayVirtualCluster") as cluster:
        with pytest.raises(ValueError, match="must match"):
            setup_sft_v2(master, MagicMock())
        cluster.assert_not_called()


def _load_master(config_path: Path) -> MasterConfig:
    register_omegaconf_resolvers()
    config = load_config(config_path)
    return MasterConfig.model_validate(OmegaConf.to_container(config, resolve=True))


@pytest.mark.parametrize(
    "config_path",
    [
        *sorted(_MIMO_CONFIGS.glob("vlm_sft-mimo-nm4-*.yaml")),
        *(
            _REPO / "examples/configs/sft_v2_tests" / name
            for name in (
                "nm4_generalist_16n_mxfp8_cp64ep64_gbs4.yaml",
                "nm4_generalist_18n_mxfp8_cp64ep64_gbs4_mimo.yaml",
                "nm4_generalist_128n_mxfp8_cp64ep64_gbs32_compactmuon_nooffload.yaml",
            )
        ),
    ],
    ids=lambda path: path.name,
)
def test_nm4_example_configs_pass(config_path: Path) -> None:
    """Production NM4 configs keep passing; the T=2 smoke configs carry the block."""
    master = _load_master(config_path)
    # The NM4 HF exports and Megatron checkpoints these configs name declare no T.
    # They are not on CI, so stub the two readers, and check what they are given.
    with (
        patch.object(
            nm4, "_hf_config_video_temporal_patch_size", return_value=1
        ) as hf_t,
        patch.object(
            nm4, "run_config_video_temporal_patch_size", return_value=1
        ) as run_config_t,
    ):
        _validate_video_temporal_patch_size(master)

    options = master.data["energon"].task_encoder.options
    video_tc = resolve_video_temporal_compression(master.policy)
    pretrained = master.policy.get("pretrained_checkpoint")
    if video_tc is not None:
        # The block sets T; no checkpoint is read.
        hf_t.assert_not_called()
        run_config_t.assert_not_called()
    elif pretrained is not None and pretrained["format"] == "megatron_bridge":
        run_config_t.assert_called_once_with(pretrained["path"])
        hf_t.assert_not_called()
    else:
        hf_t.assert_called_once_with(master.policy["model_name"])
        run_config_t.assert_not_called()
    if "-video-tc-" in config_path.name:
        assert options["temporal_patch_size"] == 2
        assert video_tc == VideoTemporalCompressionConfig(
            temporal_patch_size=2, init_missing_video_embedder=True
        )
    else:
        assert options["temporal_patch_size"] == 1
        assert video_tc is None


def test_video_tc_smoke_config_starts_from_the_parent_hf_export() -> None:
    """The T=2 smoke config inherits the parent's direct HF start.

    The parent starts from an NM4 HF export that declares T=1. The policy block,
    not the export's config, sets the model T, and init_missing_video_embedder
    lets the HF import derive the video patch embedder.
    """
    register_omegaconf_resolvers()
    config = load_config(
        _MIMO_CONFIGS / "vlm_sft-mimo-nm4-19n4g-512k-video-tc-smoke.yaml"
    )
    parent = load_config(_MIMO_CONFIGS / "vlm_sft-mimo-nm4-19n4g-512k.yaml")
    master = MasterConfig.model_validate(OmegaConf.to_container(config, resolve=True))
    assert master.checkpointing.pretrained_checkpoint is None
    assert master.policy.get("pretrained_checkpoint") is None
    assert master.policy["model_name"] == parent.policy.model_name
    assert resolve_video_temporal_compression(master.policy) == (
        VideoTemporalCompressionConfig(
            temporal_patch_size=2, init_missing_video_embedder=True
        )
    )
    with patch.object(
        nm4, "_hf_config_video_temporal_patch_size", return_value=1
    ) as source_t:
        _validate_video_temporal_patch_size(master)
    source_t.assert_not_called()
