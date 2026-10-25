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

uv run --group test --extra mcore bash tests/run_unit.sh "${test_files[@]}"
