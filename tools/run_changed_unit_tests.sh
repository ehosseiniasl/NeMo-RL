#!/usr/bin/env bash
set -euo pipefail

: "${TEST_CHANGED_FILES:?This job has no changed unit-test files}"

test_files=()
while IFS= read -r path; do
    [[ -n "$path" ]] || continue
    [[ "$path" == tests/unit/*/test*.py || "$path" == tests/unit/test*.py ]] || {
        echo "Invalid changed unit-test path: $path" >&2
        exit 2
    }
    [[ -f "$path" ]] || { echo "Changed test file not found: $path" >&2; exit 2; }
    test_files+=("unit/${path#tests/unit/}")
done <<< "$TEST_CHANGED_FILES"

((${#test_files[@]})) || { echo "No changed unit-test files were provided" >&2; exit 2; }

uv sync --group test --extra mcore
# The public and internal CUTLASS wheels overlap. Install the internal wheel
# last, as in docker/Dockerfile's MCore actor venvs, to avoid a mixed module tree.
uv sync --frozen --group test --extra mcore --reinstall-package nvidia-cutlass-dsl-internal
# Keep the repaired environment intact when starting pytest.
uv run --no-sync --group test --extra mcore bash tests/run_unit.sh "${test_files[@]}"
