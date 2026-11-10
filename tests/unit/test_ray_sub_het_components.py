"""Execute Ray component selection and launch code with Slurm commands stubbed."""

import os
import subprocess
from pathlib import Path

import pytest

RAY_SUB = Path(__file__).resolve().parents[2] / "ray.sub"


def _section(start: str, end: str) -> str:
    text = RAY_SUB.read_text()
    return text[text.index(start) : text.index(end, text.index(start))]


def _run(
    tmp_path: Path,
    *,
    limit: str = "",
    het_size: str = "2",
    dedicated: str = "0",
    judge_gpus: str = "4",
) -> subprocess.CompletedProcess:
    script = "\n".join(
        [
            "set -eou pipefail",
            # The excluded judge advertises fewer GPUs. Including it in the
            # GRES query must fail instead of silently passing this regression.
            """sinfo() {
                printf '%s\\n' "$@" > "$SINFO_ARGS"
                echo gpu:8
                if [[ "$*" == *judge* ]]; then echo "gpu:$JUDGE_GPUS"; fi
            }
            scontrol() { printf '%s\\n' "${3//,/ }" | tr ' ' '\\n'; }
            log_phase() { :; }
            srun() {
                printf 'size=%s component=%s %s\\n' "$SLURM_HET_SIZE" "$NRL_SLURM_HET_COMPONENT" "$*" >> "$SRUN_ARGS"
            }""",
            _section(
                "maybe_gres_arg() {",
                "########################################################\n# Function to detect the number of CPUs",
            ),
            _section("RAY_HET_SIZE=", "# Detect GRES support"),
            "GRES_ARG=$(maybe_gres_arg)",
            _section("declare -A NODE_HET_COMPONENT", "# Track backgrounded srun"),
            'printf "NODES=%s\\n" "${nodes_array[*]}"',
            "head_node=${nodes_array[0]}",
            "declare -A SRUN_PIDS",
            'COMMON_SRUN_ARGS="$GRES_ARG"; CPUS_PER_WORKER=8; head_cmd=:; worker_cmd=:',
            _section(
                'log_phase "launching Ray head + worker sruns"',
                "# Wait for the head container",
            ),
            "wait",
        ]
    )
    env = {
        k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "RAY_HET_"))
    }
    env.update(
        SLURM_HET_SIZE=het_size,
        RAY_HET_COMPONENTS=limit,
        SLURM_JOB_NODELIST="train1,train2",
        SLURM_JOB_PARTITION="batch",
        SLURM_JOB_NODELIST_HET_GROUP_0="train1,train2",
        SLURM_JOB_NODELIST_HET_GROUP_1="judge",
        SLURM_JOB_NUM_NODES_HET_GROUP_0="2",
        SLURM_JOB_NUM_NODES_HET_GROUP_1="1",
        GPUS_PER_NODE="8",
        JUDGE_GPUS=judge_gpus,
        DEDICATED_RAY_HEAD=dedicated,
        LOG_DIR=str(tmp_path),
        SINFO_ARGS=str(tmp_path / "sinfo-args"),
        SRUN_ARGS=str(tmp_path / "srun-args"),
    )
    return subprocess.run(
        ["bash", "-c", script], env=env, capture_output=True, text=True
    )


@pytest.mark.parametrize("dedicated", ["0", "1"])
def test_judge_excluded_without_hiding_hetjob(tmp_path, dedicated):
    result = _run(tmp_path, limit="1", dedicated=dedicated)
    assert result.returncode == 0, result.stderr
    assert "NODES=train1 train2" in result.stdout
    assert "judge" not in (tmp_path / "sinfo-args").read_text()
    steps = (tmp_path / "srun-args").read_text().splitlines()
    assert len(steps) == 2
    assert all("size=2 component=0 --het-group=0" in step for step in steps)


def test_unrestricted_hetjob_still_checks_every_component(tmp_path):
    result = _run(tmp_path)
    assert result.returncode == 1
    assert "mixed GPU counts" in result.stderr
    assert "train1,train2,judge" in (tmp_path / "sinfo-args").read_text()


@pytest.mark.parametrize("limit", ["", "2"])
def test_all_components_remain_available_when_requested(tmp_path, limit):
    result = _run(tmp_path, limit=limit, judge_gpus="8")
    assert result.returncode == 0, result.stderr
    assert "NODES=train1 train2 judge" in result.stdout
    steps = (tmp_path / "srun-args").read_text().splitlines()
    assert len(steps) == 3
    assert sum("size=2 component=0 --het-group=0" in step for step in steps) == 2
    assert sum("size=2 component=1 --het-group=1" in step for step in steps) == 1


def test_non_heterogeneous_job_uses_ordinary_steps(tmp_path):
    result = _run(tmp_path, het_size="")
    assert result.returncode == 0, result.stderr
    assert "NODES=train1 train2" in result.stdout
    steps = (tmp_path / "srun-args").read_text().splitlines()
    assert len(steps) == 2
    assert all("--het-group" not in step for step in steps)


@pytest.mark.parametrize("limit", ["0", "3", "-1", "01", "abc"])
def test_invalid_component_limits_fail_before_slurm_queries(tmp_path, limit):
    result = _run(tmp_path, limit=limit)
    assert result.returncode == 1
    assert "RAY_HET_COMPONENTS must be between 1 and SLURM_HET_SIZE" in result.stderr
    assert not (tmp_path / "sinfo-args").exists()
    assert not (tmp_path / "srun-args").exists()
