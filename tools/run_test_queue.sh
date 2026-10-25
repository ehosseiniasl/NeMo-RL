#!/usr/bin/env bash
set -euo pipefail

# MR unit jobs reserve a full node and run one test script in one container
# step. The script receives its changed-file group through TEST_CHANGED_FILES.
: "${RL_REPO_DIR:?RL_REPO_DIR must point to the checked-out RL repository}"
: "${CONTAINER:?CONTAINER must point to the RL Gym sqsh image}"
: "${SLURM_JOB_ID:?This script must run inside its Slurm allocation}"

: "${TEST_QUEUE_NODE_GPUS:=4}"
cpus_per_task="${TEST_CPUS_PER_SCRIPT:-${SLURM_CPUS_ON_NODE:-144}}"

list_path="${1:?Usage: run_test_queue.sh <suite-list>}"
[[ "$list_path" = /* ]] || list_path="$RL_REPO_DIR/$list_path"
[[ -f "$list_path" ]] || { echo "Suite list not found: $list_path" >&2; exit 2; }

tests=()
while IFS= read -r raw_line || [[ -n "$raw_line" ]]; do
    script="${raw_line%%#*}"
    script="$(printf '%s' "$script" | tr -d '\r' | sed -E 's/^\s+|\s+$//g')"
    [[ -z "$script" ]] && continue
    [[ "$script" == *.sh ]] || { echo "Expected a .sh script path, got: $script" >&2; exit 2; }
    [[ "$script" != /* && "/$script/" != *"/../"* ]] || {
        echo "Script paths must stay inside the RL repository: $script" >&2
        exit 2
    }
    [[ -f "$RL_REPO_DIR/$script" ]] || { echo "Test script not found: $script" >&2; exit 2; }
    tests+=("$script")
done < "$list_path"

if ((${#tests[@]} != 1)); then
    echo "Expected exactly one test script per MR job; found ${#tests[@]}" >&2
    exit 2
fi

script="${tests[0]}"
queue_dir="${RL_REPO_DIR}/.ci-queue-${SLURM_JOB_ID}"
worktree="${queue_dir}/worktree-0"
mkdir -p "$queue_dir"
cleanup_worktree() {
    git -c "safe.directory=$RL_REPO_DIR" -C "$RL_REPO_DIR" \
        worktree remove --force "$worktree" >/dev/null 2>&1 || true
    rm -rf "$queue_dir"
}
trap cleanup_worktree EXIT

git -c "safe.directory=$RL_REPO_DIR" -C "$RL_REPO_DIR" \
    worktree add --quiet --detach "$worktree" HEAD
while read -r submodule_path; do
    [[ -n "$submodule_path" ]] || continue
    source_path="$RL_REPO_DIR/$submodule_path"
    target_path="$worktree/$submodule_path"
    [[ -d "$source_path" ]] || { echo "Checked-out submodule is missing: $source_path" >&2; exit 2; }
    rm -rf "$target_path"
    mkdir -p "$(dirname "$target_path")"
    ln -s "$source_path" "$target_path"
done < <(git -c "safe.directory=$RL_REPO_DIR" -C "$RL_REPO_DIR" \
    config -f .gitmodules --get-regexp path | awk '{print $2}')

echo "[unit] start $script (gpus=$TEST_QUEUE_NODE_GPUS cpus=$cpus_per_task)"
srun --nodes=1 --ntasks=1 --cpus-per-task="$cpus_per_task" \
    --gres="gpu:${TEST_QUEUE_NODE_GPUS}" \
    --export=ALL \
    --container-image="$CONTAINER" \
    --container-mounts="/lustre:/lustre" \
    --container-workdir="$worktree" \
    env FAST=1 PYTEST_ADDOPTS="${PYTEST_ADDOPTS:+$PYTEST_ADDOPTS }--maxfail=0" \
        TEST_CHANGED_FILES="${TEST_CHANGED_FILES:-}" \
        GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory \
        GIT_CONFIG_VALUE_0="$worktree" \
        bash "$worktree/$script"
