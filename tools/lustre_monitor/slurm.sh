#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.
# Sourced by ray.sub; defaults live here rather than in individual launchers.
export LUSTRE_MONITOR_ALLOY=${LUSTRE_MONITOR_ALLOY:-0}
export LUSTRE_MONITOR_FILESYSTEM=${LUSTRE_MONITOR_FILESYSTEM:-ocagas01}
export LUSTRE_MONITOR_MDT=${LUSTRE_MONITOR_MDT:-MDT000b}
export LUSTRE_MONITOR_INTERVAL=${LUSTRE_MONITOR_INTERVAL:-10}
export LUSTRE_MONITOR_NODE_LIMIT=${LUSTRE_MONITOR_NODE_LIMIT:-8000}
export LUSTRE_MONITOR_CONSECUTIVE=${LUSTRE_MONITOR_CONSECUTIVE:-2}
export LUSTRE_MONITOR_TIMEOUT=${LUSTRE_MONITOR_TIMEOUT:-40}
export LUSTRE_MONITOR_STARTUP_TIMEOUT=${LUSTRE_MONITOR_STARTUP_TIMEOUT:-180}
export LUSTRE_MONITOR_READ_TIMEOUT=${LUSTRE_MONITOR_READ_TIMEOUT:-5}
export LUSTRE_MONITOR_LCTL=${LUSTRE_MONITOR_LCTL:-/usr/sbin/lctl}

lustre_monitor_select_mode() {
    case "${LUSTRE_MONITOR_MODE:-}" in
        off) return 0 ;;
        ''|observe|enforce) ;;
        *) echo '[ERROR] LUSTRE_MONITOR_MODE must be off, observe, or enforce' >&2; return 1 ;;
    esac
    local prefix="mdc.$LUSTRE_MONITOR_FILESYSTEM-$LUSTRE_MONITOR_MDT-"
    local counters counter default_mode=observe selected=0
    if counters=$(timeout -k 1 "$LUSTRE_MONITOR_READ_TIMEOUT" "$LUSTRE_MONITOR_LCTL" get_param -N 'mdc.*.md_stats' 2>/dev/null); then
        while IFS= read -r counter; do
            if [[ "$counter" == mdc.ocagas01-MDT000b-?*.md_stats ]]; then default_mode=enforce; fi
            if [[ "$counter" == "$prefix"?*.md_stats ]]; then selected=1; fi
        done <<< "$counters"
    fi
    if [[ "$selected" == 0 ]]; then
        if [[ "${LUSTRE_MONITOR_MODE:-}" == enforce ]]; then
            echo "[ERROR] Cannot read Lustre counter names for ${prefix}*.md_stats; enforcement requires them" >&2
            return 1
        fi
        echo "[WARNING] Cannot read Lustre counter names for ${prefix}*.md_stats; continuing with monitoring off" >&2
        export LUSTRE_MONITOR_MODE=off
        return 0
    fi
    export LUSTRE_MONITOR_MODE=${LUSTRE_MONITOR_MODE:-$default_mode}
}

lustre_monitor_start() {
    lustre_monitor_select_mode || return 1
    [[ "$LUSTRE_MONITOR_MODE" != off ]] || return 0
    [[ "$LUSTRE_MONITOR_ALLOY" =~ ^[01]$ ]] || return 1
    [[ "$LUSTRE_MONITOR_STARTUP_TIMEOUT" =~ ^[1-9][0-9]*$ ]] || return 1
    local leader=${SLURM_HET_JOB_ID:-${SLURM_JOB_ID_HET_GROUP_0:-$SLURM_JOB_ID}}
    [[ "$leader" =~ ^[1-9][0-9]*$ ]] || return 1
    export LUSTRE_MONITOR_JOB_ID=$leader
    mkdir -p "/raid/scratch/$USER"
    LUSTRE_MONITOR_DIR=$(mktemp -d "/raid/scratch/$USER/lustre-monitor-$leader.XXXXXX")
    export LUSTRE_MONITOR_DIR
    cp "$SUBMIT_DIR/tools/lustre_monitor/"{monitor.py,slurm.py,slurm.sh,loki.alloy} "$LUSTRE_MONITOR_DIR/"
    echo "[LUSTRE_MONITOR] mode=$LUSTRE_MONITOR_MODE node=$(hostname) directory=$LUSTRE_MONITOR_DIR"
    bash "$LUSTRE_MONITOR_DIR/slurm.sh" &
    LUSTRE_MONITOR_PID=$!
    local deadline=$((SECONDS + LUSTRE_MONITOR_STARTUP_TIMEOUT + 30))
    while [[ ! -f "$LUSTRE_MONITOR_DIR/ready" ]]; do
        if ! kill -0 "$LUSTRE_MONITOR_PID" 2>/dev/null || (( SECONDS > deadline )); then
            echo '[ERROR] Lustre observer failed startup; refusing to start Ray' >&2
            return 1
        fi
        sleep 1
    done
}

lustre_monitor_check() {
    [[ -n "${LUSTRE_MONITOR_PID:-}" ]] || return 0
    if ! kill -0 "$LUSTRE_MONITOR_PID" 2>/dev/null; then
        echo "[ERROR] Lustre observer exited; mode=$LUSTRE_MONITOR_MODE logs=$LUSTRE_MONITOR_DIR" >&2
        if [[ "$LUSTRE_MONITOR_MODE" == enforce ]]; then
            return 1
        fi
        wait "$LUSTRE_MONITOR_PID" 2>/dev/null || true
        LUSTRE_MONITOR_PID=
    fi
}

lustre_monitor_stop() {
    [[ -n "${LUSTRE_MONITOR_PID:-}" ]] || return 0
    kill -TERM "$LUSTRE_MONITOR_PID" 2>/dev/null || true
    for ((i=0; i<25; i++)); do
        kill -0 "$LUSTRE_MONITOR_PID" 2>/dev/null || break
        sleep 1
    done
    kill -KILL "$LUSTRE_MONITOR_PID" 2>/dev/null || true
    wait "$LUSTRE_MONITOR_PID" 2>/dev/null || true
    LUSTRE_MONITOR_PID=
}

lustre_monitor_run() {
    set -euo pipefail
    local leader=${SLURM_HET_JOB_ID:-${SLURM_JOB_ID_HET_GROUP_0:-${SLURM_JOB_ID:-}}}
    [[ "$leader" =~ ^[1-9][0-9]*$ && "$LUSTRE_MONITOR_JOB_ID" == "$leader" ]] || {
        echo '[ERROR] Observer cancellation target must match this allocation leader' >&2
        return 2
    }
    cd "$LUSTRE_MONITOR_DIR"
    export UV_CACHE_DIR="$LUSTRE_MONITOR_DIR/uv-cache"
    export LUSTRE_MONITOR_LOG_FILE="$LUSTRE_MONITOR_DIR/events.jsonl"
    controller_pid= alloy_pid= rc=0 stopping=0
    finish() {
        local status=$?
        trap - EXIT TERM INT HUP
        if [[ "$stopping" == 0 && "$status" != 3 && "$LUSTRE_MONITOR_MODE" == enforce ]]; then
            echo "[LUSTRE_MONITOR] observer_failure exit=$status; cancelling allocation $LUSTRE_MONITOR_JOB_ID" >&2
            scancel "$LUSTRE_MONITOR_JOB_ID" &
            local cancel_pid=$!
            for ((i=0; i<10; i++)); do
                kill -0 "$cancel_pid" 2>/dev/null || break
                sleep 1
            done
            kill -KILL "$cancel_pid" 2>/dev/null || true
            wait "$cancel_pid" || {
                echo '[LUSTRE_MONITOR] ERROR: cancellation failed; manual action required' >&2
                status=2
            }
        fi
        if [[ -n "$controller_pid" ]]; then
            kill -TERM "$controller_pid" 2>/dev/null || true
            for ((i=0; i<8; i++)); do
                kill -0 "$controller_pid" 2>/dev/null || break
                sleep 1
            done
            kill -KILL "$controller_pid" 2>/dev/null || true
            wait "$controller_pid" 2>/dev/null || true
        fi
        if [[ -n "$alloy_pid" ]]; then
            sleep 2
            kill -TERM "$alloy_pid" 2>/dev/null || true
            for ((i=0; i<10; i++)); do
                kill -0 "$alloy_pid" 2>/dev/null || break
                sleep 1
            done
            kill -KILL "$alloy_pid" 2>/dev/null || true
            wait "$alloy_pid" 2>/dev/null || true
        fi
        rm -rf -- ./uv-cache || echo '[WARNING] Could not remove observer uv cache' >&2
        exit "$status"
    }
    trap finish EXIT
    trap 'stopping=1; exit 143' TERM HUP
    trap 'stopping=1; exit 130' INT
    if [[ "$LUSTRE_MONITOR_ALLOY" == 1 ]]; then
        : "${LUSTRE_MONITOR_ALLOY_BINARY:?Set a host-accessible Alloy executable}"
        : "${LOKI_PUSH_URL:?Set the approved Loki endpoint}"
        [[ -x "$LUSTRE_MONITOR_ALLOY_BINARY" ]] || {
            echo 'LUSTRE_MONITOR_ALLOY_BINARY is not executable' >&2
            return 2
        }
        for name in LOKI_CA_FILE LOKI_CERT_FILE LOKI_KEY_FILE; do
            [[ -f "${!name:-}" && -r "${!name:-}" ]] || { echo "Missing readable file for $name" >&2; return 2; }
        done
        touch "$LUSTRE_MONITOR_LOG_FILE"
        "$LUSTRE_MONITOR_ALLOY_BINARY" validate ./loki.alloy
        "$LUSTRE_MONITOR_ALLOY_BINARY" run ./loki.alloy \
            --server.http.listen-addr=127.0.0.1:12349 --disable-reporting \
            --storage.path="$LUSTRE_MONITOR_DIR/alloy-state" > alloy.log 2>&1 &
        alloy_pid=$!
        sleep 2
        kill -0 "$alloy_pid" || return 2
    fi
    uv run --no-project --no-config --offline --no-python-downloads \
        --python /usr/bin/python3 python -I -u ./slurm.py \
        --mode "$LUSTRE_MONITOR_MODE" --filesystem "$LUSTRE_MONITOR_FILESYSTEM" \
        --mdt "$LUSTRE_MONITOR_MDT" --interval "$LUSTRE_MONITOR_INTERVAL" \
        --node-limit "$LUSTRE_MONITOR_NODE_LIMIT" --consecutive "$LUSTRE_MONITOR_CONSECUTIVE" \
        --timeout "$LUSTRE_MONITOR_TIMEOUT" --startup-timeout "$LUSTRE_MONITOR_STARTUP_TIMEOUT" \
        --read-timeout "$LUSTRE_MONITOR_READ_TIMEOUT" --lctl "$LUSTRE_MONITOR_LCTL" \
        --log-file "$LUSTRE_MONITOR_LOG_FILE" --ready-file "$LUSTRE_MONITOR_DIR/ready" &
    controller_pid=$!
    while kill -0 "$controller_pid" 2>/dev/null; do
        if [[ -n "$alloy_pid" ]] && ! kill -0 "$alloy_pid" 2>/dev/null; then
            echo "[LUSTRE_MONITOR] WARNING: Alloy exited; local observation continues; see $LUSTRE_MONITOR_DIR/alloy.log" >&2
            wait "$alloy_pid" 2>/dev/null || true
            alloy_pid=
        fi
        sleep 1
    done
    wait "$controller_pid" || rc=$?
    controller_pid=
    return "$rc"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    lustre_monitor_run
fi
