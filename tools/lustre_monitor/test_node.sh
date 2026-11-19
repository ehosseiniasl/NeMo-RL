#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.
set -euo pipefail
mkdir -p "/raid/scratch/$USER"
run_dir=$(mktemp -d "/raid/scratch/$USER/lustre-monitor-${SLURM_JOB_ID}.XXXXXX")
tar -xz --no-same-owner -C "$run_dir"
cd "$run_dir"
printf 'Job=%s Node=%s Logs=%s\n' "$SLURM_JOB_ID" "$(hostname)" "$run_dir" >&2
export UV_CACHE_DIR="$run_dir/uv-cache"
command -v uv >/dev/null || { echo 'uv is required on the compute host' >&2; exit 2; }
runtime=(uv run --no-project --no-config --offline --no-python-downloads --python /usr/bin/python3)
helper="$run_dir/lustre_monitor/monitor.py"
alloy_pid=
finish() {
    local rc=$?
    trap - EXIT
    if [[ -n "$alloy_pid" ]]; then
        sleep 3
        kill -TERM "$alloy_pid" 2>/dev/null || true
        for ((i=0; i<15; i++)); do
            kill -0 "$alloy_pid" 2>/dev/null || break
            sleep 1
        done
        kill -KILL "$alloy_pid" 2>/dev/null || true
        wait "$alloy_pid" 2>/dev/null || true
        echo "Alloy diagnostics (tail):" >&2
        tail -n 15 "$run_dir/alloy.log" >&2
    fi
    echo "Probe exit=$rc; retained node-local files: $run_dir" >&2
    exit "$rc"
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
case "${TEST_ALLOY:-0}" in
    0) ;;
    1)
        : "${ALLOY_BINARY:?Set ALLOY_BINARY to the accessible Alloy executable}"
        : "${LOKI_PUSH_URL:?Set the approved Loki push endpoint}"
        for name in LOKI_CA_FILE LOKI_CERT_FILE LOKI_KEY_FILE; do
            [[ -r "${!name:-}" ]] || { echo "Missing readable $name" >&2; exit 2; }
        done
        export LUSTRE_MONITOR_LOG_FILE="$run_dir/collector.jsonl"
        touch "$LUSTRE_MONITOR_LOG_FILE"
        "$ALLOY_BINARY" validate "$run_dir/lustre_monitor/loki.alloy"
        "$ALLOY_BINARY" run --server.http.listen-addr=127.0.0.1:12349 \
            --storage.path="$run_dir/alloy-state" --disable-reporting \
            "$run_dir/lustre_monitor/loki.alloy" > "$run_dir/alloy.log" 2>&1 &
        alloy_pid=$!
        sleep 2
        kill -0 "$alloy_pid" || { echo 'Alloy startup failed' >&2; exit 2; }
        ;;
    *) echo 'TEST_ALLOY must be 0 or 1' >&2; exit 2 ;;
esac
"${runtime[@]}" "$helper" sample --job-id "$SLURM_JOB_ID" \
    --interval 10 --samples 6 --log-file "$run_dir/node.jsonl" |
    "${runtime[@]}" "$helper" collect --job-id "$SLURM_JOB_ID" \
        --nodes "${SLURMD_NODENAME:-$(hostname)}" --mode observe --timeout 40 \
        --log-file "$run_dir/collector.jsonl"
if [[ -n "$alloy_pid" ]]; then
    kill -0 "$alloy_pid" || { echo 'Alloy exited during the probe' >&2; exit 2; }
fi
