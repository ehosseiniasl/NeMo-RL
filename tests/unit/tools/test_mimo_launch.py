# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Check MIMO launch commands against the HF recipe's null checkpoint block."""

import os
import shlex
import subprocess
from pathlib import Path

import pytest

from nemo_rl.utils.config import load_config, parse_hydra_overrides

ROOT = Path(__file__).resolve().parents[3]
RECIPE_DIR = ROOT / "examples/configs/sft_v2_tests/mimo"


@pytest.mark.parametrize("checkpoint", [None, "", "null", "/native/checkpoint"])
def test_launcher_checkpoint_override(
    checkpoint: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sbatch = tmp_path / "sbatch"
    sbatch.write_text("#!/bin/sh\nprintf '%s\\n' \"$COMMAND\"\n")
    sbatch.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("MOUNTS", "/tmp:/tmp")
    monkeypatch.setenv("GPUS_PER_NODE", "4")
    monkeypatch.delenv("MIMO_PRETRAINED_CHECKPOINT", raising=False)
    if checkpoint is not None:
        monkeypatch.setenv("MIMO_PRETRAINED_CHECKPOINT", checkpoint)
    recipe = RECIPE_DIR / "vlm_sft-mimo-nm4-19n4g-512k.yaml"
    command = subprocess.check_output(
        [
            "bash",
            str(RECIPE_DIR / "launch.sh"),
            str(recipe),
            "3,16",
            "sft.max_num_steps=1",
        ],
        text=True,
    )
    arguments = shlex.split(command)
    overrides = arguments[arguments.index("--config") + 2 :]
    config = parse_hydra_overrides(load_config(recipe), overrides)
    assert config.sft.max_num_steps == 1
    if checkpoint in (None, "", "null"):
        assert config.checkpointing.pretrained_checkpoint is None
        assert config.policy.pretrained_checkpoint is None
    else:
        assert config.checkpointing.pretrained_checkpoint == {
            "format": "megatron_bridge",
            "path": checkpoint,
        }
