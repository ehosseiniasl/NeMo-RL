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

"""Exercise selected ray.sub bootstrap blocks without Slurm, Ray or an image."""

import itertools
import subprocess
import tempfile
import unittest
from pathlib import Path

RAY_SUB = Path(__file__).resolve().parents[2] / "ray.sub"
FORWARDING_START = "# Preserve image defaults for unset variables"
SETUP_START = (
    "  # The selected setup must succeed before any Ray start or readiness marker.\n"
)
VARIABLES = (
    "NEMO_RL_VENV_DIR",
    "PYTHONPATH",
    "NRL_FORCE_REBUILD_VENVS",
    "NEMO_RL_PY_EXECUTABLES_SYSTEM",
)


def _forwarding_block() -> str:
    text = RAY_SUB.read_text()
    start = text.index(FORWARDING_START)
    end = text.index('COMMON_SRUN_ARGS+=" --no-container-mount-home"', start)
    return text[start:end]


def _setup_blocks() -> list[str]:
    chunks = RAY_SUB.read_text().split(SETUP_START)
    if len(chunks) != 3:
        raise AssertionError("Both Ray setup blocks must be tested")
    # Unescape the generated head/worker heredoc exactly once.
    return [
        (SETUP_START + chunk.split("\n  fi\n", 1)[0] + "\n  fi\n").replace("\\$", "$")
        for chunk in chunks[1:]
    ]


def _forward(values: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            "/bin/bash",
            "-c",
            'set -eou pipefail\nGRES_ARG="--gres=none"\n'
            + _forwarding_block()
            + '\nprintf "%s\\n" "$COMMON_SRUN_ARGS"\n',
        ],
        env={"PATH": "/usr/bin:/bin", "UNRELATED_VALUE": "ignored", **values},
        capture_output=True,
        text=True,
        timeout=10,
    )


class TestRayBootstrap(unittest.TestCase):
    def test_unset_variables_preserve_default_image_environment(self) -> None:
        result = _forward({})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "--gres=none")

    def test_only_present_variables_are_forwarded_in_stable_order(self) -> None:
        for present in itertools.product((False, True), repeat=len(VARIABLES)):
            values = {
                name: "value with spaces"
                for name, enabled in zip(VARIABLES, present, strict=True)
                if enabled
            }
            with self.subTest(present=present):
                result = _forward(values)
                expected = "--gres=none"
                if values:
                    expected += " --container-env=" + ",".join(values)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), expected)

    def test_explicit_empty_value_is_forwarded(self) -> None:
        result = _forward({"NEMO_RL_VENV_DIR": ""})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.strip(), "--gres=none --container-env=NEMO_RL_VENV_DIR"
        )

    def test_all_four_names_match_the_native_forwarding_flag(self) -> None:
        result = _forward(dict(zip(VARIABLES, ("/qualified", "/gym", "false", "0"))))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.strip(), "--gres=none --container-env=" + ",".join(VARIABLES)
        )

    def test_setup_failure_stops_before_ray_or_ready_marker(self) -> None:
        for role, block in zip(("head", "worker"), _setup_blocks(), strict=True):
            for returncode in (1, 17, 126):
                with self.subTest(role=role, returncode=returncode):
                    self._check_setup(block, selected=True, returncode=returncode)

    def test_missing_setup_stops_before_ray_or_ready_marker(self) -> None:
        for block in _setup_blocks():
            self._check_setup(block, selected=True, returncode=None)

    def test_successful_and_unselected_setup_reach_next_phase(self) -> None:
        for block in _setup_blocks():
            self._check_setup(block, selected=True, returncode=0)
            self._check_setup(block, selected=False, returncode=None)

    def _check_setup(
        self, block: str, *, selected: bool, returncode: int | None
    ) -> None:
        with tempfile.TemporaryDirectory(prefix="ray-bootstrap-") as temporary:
            folder = Path(temporary)
            setup = folder / "setup.sh"
            if returncode is not None:
                setup.write_text("#!/bin/bash\nexit " + str(returncode) + "\n")
            script = (
                block
                + '\nprintf started > "$LOG_DIR/RAY_STARTED"\n'
                + 'printf ready > "$LOG_DIR/READY"\n'
            )
            result = subprocess.run(
                ["/bin/bash", "-c", script],
                env={
                    "PATH": "/usr/bin:/bin",
                    "SETUP_COMMAND_FILE": str(setup) if selected else "",
                    "LOG_DIR": str(folder),
                },
                capture_output=True,
                text=True,
                timeout=10,
            )
            success = not selected or returncode == 0
            expected = 0 if success else (returncode if returncode is not None else 1)
            self.assertEqual(result.returncode, expected, result.stderr)
            self.assertEqual((folder / "ENDED").exists(), not success)
            self.assertEqual((folder / "RAY_STARTED").exists(), success)
            self.assertEqual((folder / "READY").exists(), success)

    def test_ray_site_packages_are_not_patched_in_place(self) -> None:
        self.assertNotIn("/ray/_private/runtime_env/nsight.py", RAY_SUB.read_text())


if __name__ == "__main__":
    unittest.main()
