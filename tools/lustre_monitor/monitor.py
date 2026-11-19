# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""Standalone Lustre sampler and stdin collector; no training dependencies."""

import argparse
import itertools
import json
import logging
import logging.handlers
import math
import os
import re
import select
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Snapshot:
    timestamp: float
    start: str
    counts: dict[str, int]


def parse_snapshot(text: str, *, filesystem: str, mdt: str) -> dict[str, Snapshot]:
    """Parse only explicitly selected MDC instances, rejecting incomplete data."""
    snapshots = {}
    target = None
    stamp = None
    start = None
    counts = {}

    def finish() -> None:
        if target is None:
            return
        if stamp is None or start is None or target in snapshots:
            raise ValueError(f"Missing timestamps or duplicate target: {target}")
        snapshots[target] = Snapshot(stamp, start, counts.copy())

    header = re.compile(
        rf"mdc\.{re.escape(filesystem)}-{re.escape(mdt)}-\S+\.md_stats="
    )
    for line in text.splitlines():
        fields = line.split()
        if not fields:
            continue
        if line.startswith("mdc."):
            finish()
            if not header.fullmatch(line):
                raise ValueError(f"Unexpected counter target: {line}")
            target, stamp, start, counts = line[:-1], None, None, {}
        elif target is not None and fields[0] == "snapshot_time":
            stamp = float(fields[1])
            if not math.isfinite(stamp):
                raise ValueError("Nonfinite snapshot timestamp")
        elif target is not None and fields[0] == "start_time":
            start = fields[1]
        elif len(fields) >= 3 and fields[2] == "samples":
            value = int(fields[1])
            if target is None or value < 0 or fields[0] in counts:
                raise ValueError("Malformed or duplicate counter")
            counts[fields[0]] = value
    finish()
    if not snapshots:
        raise ValueError("No selected MDC counters found")
    return snapshots


def calculate_rates(
    before: dict[str, Snapshot], after: dict[str, Snapshot]
) -> list[dict]:
    """Calculate per-client deltas; resets invalidate the entire interval."""
    if before.keys() != after.keys():
        raise ValueError("MDC instances appeared or disappeared")
    result = []
    for target in sorted(after):
        old, new = before[target], after[target]
        elapsed = new.timestamp - old.timestamp
        if old.start != new.start or elapsed <= 0:
            raise ValueError(f"Counter reset or invalid interval: {target}")
        deltas = {
            op: new.counts.get(op, 0) - old.counts.get(op, 0)
            for op in old.counts.keys() | new.counts.keys()
        }
        if any(value < 0 for value in deltas.values()):
            raise ValueError(f"Counter decreased: {target}")
        result.append(
            {
                "target": target,
                "snapshot_time": new.timestamp,
                "seconds": elapsed,
                "operation_deltas": deltas,
                "ops_per_second": sum(deltas.values()) / elapsed,
            }
        )
    return result


class Output:
    """Flush JSON records to stdout and optionally a bounded node-local spool."""

    def __init__(self, *, path: Path | None, common: dict, quiet_samples: bool = False):
        self.common = common
        self.quiet_samples = quiet_samples
        self.logger = logging.getLogger("lustre-monitor")
        self.logger.handlers.clear()
        self.logger.propagate = False
        self.logger.setLevel(logging.INFO)
        if path is not None:
            resolved = path.resolve()
            if not resolved.is_relative_to("/raid/scratch"):
                raise ValueError("Log file must resolve under /raid/scratch")
            resolved.parent.mkdir(parents=True, exist_ok=True)
            handler = logging.handlers.RotatingFileHandler(
                resolved, maxBytes=8 * 1024 * 1024, backupCount=2
            )
            handler.setFormatter(logging.Formatter("%(message)s"))
            self.logger.addHandler(handler)
        else:
            self.logger.addHandler(logging.NullHandler())

    def emit(self, event: str, **values: object) -> None:
        record = {**self.common, "event": event, "time": time.time(), **values}
        line = json.dumps(record, allow_nan=False, separators=(",", ":"))
        self.logger.info(line)
        if not self.quiet_samples or event not in ("node_sample", "aggregate"):
            print(line, flush=True)


def read_counters(args: argparse.Namespace) -> dict[str, Snapshot]:
    pattern = f"mdc.{args.filesystem}-{args.mdt}-*.md_stats"
    proc = subprocess.run(
        [args.lctl, "get_param", pattern],
        capture_output=True,
        text=True,
        timeout=args.read_timeout,
        check=False,
    )
    if proc.returncode:
        raise RuntimeError(f"lctl failed ({proc.returncode}): {proc.stderr[:2000]}")
    return parse_snapshot(proc.stdout, filesystem=args.filesystem, mdt=args.mdt)


def sample(args: argparse.Namespace, output: Output) -> None:
    def wait_for_interval() -> None:
        if not args.stop_on_eof:
            time.sleep(args.interval)
        elif select.select([sys.stdin], [], [], args.interval)[0]:
            if os.read(sys.stdin.fileno(), 1):
                raise ValueError("Unexpected data on sampler shutdown pipe")
            raise SystemExit(0)

    def read_snapshot() -> dict[str, Snapshot]:
        warned = False
        while True:
            try:
                return read_counters(args)
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                if not args.retry_read_errors:
                    raise
                if not warned:
                    node = os.environ.get("SLURMD_NODENAME") or socket.gethostname()
                    print(
                        f"Sampler {node} retrying counter read: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    warned = True
                wait_for_interval()

    previous = read_snapshot()
    output.emit("ready", targets=sorted(previous))
    for seq in itertools.count(1):
        if args.samples and seq > args.samples:
            break
        wait_for_interval()
        current = read_snapshot()
        rates = calculate_rates(previous, current)
        output.emit(
            "sample",
            seq=seq,
            clients=rates,
            ops_per_second=sum(row["ops_per_second"] for row in rates),
        )
        previous = current
    output.emit("complete", samples=args.samples)


class Collector:
    """Aggregate complete rounds from an explicit set of nodes."""

    def __init__(self, args: argparse.Namespace, output: Output):
        self.args = args
        self.output = output
        self.nodes = set(args.nodes.split(","))
        self.latest = {}
        self.ready = set()
        self.completed = set()
        self.pending = {}
        self.over = 0
        self.node_over = dict.fromkeys(self.nodes, 0)
        self.total_over = 0
        self.rounds = 0

    def accept(self, record: dict) -> None:
        node = record["node"]
        if node not in self.nodes or any(
            record[key] != getattr(self.args, key)
            for key in ("job_id", "filesystem", "mdt")
        ):
            raise ValueError("Record identity/scope does not match this collector")
        event = record["event"]
        if event == "ready":
            if node in self.ready:
                raise ValueError(f"Duplicate sampler on {node}")
            self.ready.add(node)
        elif event == "sample":
            rate = record["ops_per_second"]
            if type(rate) not in (int, float) or not math.isfinite(rate) or rate < 0:
                raise ValueError("Invalid rate")
            if (
                type(record["seq"]) is not int
                or type(record["time"]) not in (int, float)
                or not math.isfinite(record["time"])
            ):
                raise ValueError("Invalid sequence/timestamp")
            expected = self.latest[node]["seq"] + 1 if node in self.latest else 1
            if (
                node not in self.ready
                or node in self.completed
                or record["seq"] != expected
            ):
                raise ValueError(f"Missing, duplicate or out-of-order sample: {node}")
            self.latest[node] = record
            seq = record["seq"]
            if seq > self.rounds + 4:
                raise ValueError("Samplers are more than four rounds out of sync")
            self.pending.setdefault(seq, {})[node] = record
            self.output.emit("node_sample", source=record)
            while (
                self.rounds + 1 in self.pending
                and self.pending[self.rounds + 1].keys() == self.nodes
            ):
                self.aggregate(self.pending.pop(self.rounds + 1))
        elif event == "complete":
            if node not in self.latest or record["samples"] != self.latest[node]["seq"]:
                raise ValueError(f"Invalid completion: {node}")
            self.completed.add(node)
        elif event == "error" and record.get("message"):
            raise ValueError(f"Sampler {node} reported error: {record['message']}")
        else:
            raise ValueError(f"Sampler {node} reported {event}")

    def aggregate(self, records: dict[str, dict]) -> None:
        now = time.time()
        if any(abs(now - row["time"]) > self.args.timeout for row in records.values()):
            raise ValueError("Stale samples or excessive clock skew")
        total = sum(row["ops_per_second"] for row in records.values())
        top = max(records, key=lambda node: records[node]["ops_per_second"])
        top_rate = records[top]["ops_per_second"]
        for node, row in records.items():
            exceeded = (
                self.args.node_limit is not None
                and row["ops_per_second"] > self.args.node_limit
            )
            self.node_over[node] = self.node_over[node] + 1 if exceeded else 0
        total_exceeded = (
            self.args.total_limit is not None and total > self.args.total_limit
        )
        self.total_over = self.total_over + 1 if total_exceeded else 0
        self.over = max(self.total_over, *self.node_over.values())
        self.rounds += 1
        self.output.emit(
            "aggregate",
            reporting_nodes=len(records),
            expected_nodes=len(self.nodes),
            ops_per_second=total,
            top_node=top,
            top_node_ops_per_second=top_rate,
            consecutive_over=self.over,
            round=self.rounds,
        )
        if self.over >= self.args.consecutive:
            self.output.emit(
                "threshold_exceeded",
                mode=self.args.mode,
                node_limit=self.args.node_limit,
                total_limit=self.args.total_limit,
                ops_per_second=total,
                top_node=top,
                top_node_ops_per_second=top_rate,
                triggering_nodes=[
                    node
                    for node, count in self.node_over.items()
                    if count >= self.args.consecutive
                ],
                consecutive_over=self.over,
            )
            if self.args.mode == "enforce":
                # Exact argv prevents job-name expansion or cancellation of queued successors.
                proc = subprocess.run(
                    ["scancel", self.args.job_id],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                self.output.emit(
                    "cancel_result",
                    returncode=proc.returncode,
                    error=proc.stderr[:1000],
                )
                if proc.returncode:
                    raise RuntimeError("scancel failed")
                raise SystemExit(3)


def collect(args: argparse.Namespace, output: Output) -> None:
    collector = Collector(args, output)
    buffer = b""
    deadline = time.monotonic() + args.timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not select.select([sys.stdin], [], [], remaining)[0]:
            raise RuntimeError("Timed out waiting for a complete round of node reports")
        chunk = os.read(sys.stdin.fileno(), 65536)
        if not chunk:
            break
        buffer += chunk
        while b"\n" in buffer:
            line, buffer = buffer.split(b"\n", 1)
            if len(line) > 65536:
                raise ValueError("Oversized input record")
            old_round = collector.rounds
            collector.accept(json.loads(line))
            if collector.rounds != old_round:
                deadline = time.monotonic() + args.timeout
        if len(buffer) > 65536:
            raise ValueError("Oversized input record")
    if buffer or collector.completed != collector.nodes or collector.pending:
        raise ValueError("Incomplete sampler stream")
    output.emit("complete", rounds=collector.rounds, nodes=len(collector.nodes))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("sample", "collect"))
    parser.add_argument(
        "--job-id", required=True, help="Allocation leader ID, identical on all nodes"
    )
    parser.add_argument("--filesystem", default="ocagas01")
    parser.add_argument("--mdt", default="MDT000b")
    parser.add_argument("--log-file", type=Path)
    parser.add_argument("--lctl", default="/usr/sbin/lctl")
    parser.add_argument("--interval", type=float, default=10)
    parser.add_argument(
        "--samples",
        type=int,
        default=6,
        help="Sampling intervals; 0 runs until stopped",
    )
    parser.add_argument("--read-timeout", type=float, default=5)
    parser.add_argument(
        "--stop-on-eof", action="store_true", help="Stop sampling when stdin closes"
    )
    parser.add_argument(
        "--retry-read-errors",
        action="store_true",
        help="Retry failed lctl invocations at the sampling interval (for supervised samplers)",
    )
    parser.add_argument(
        "--nodes", help="Collector's explicit comma-separated sampler hostnames"
    )
    parser.add_argument(
        "--timeout", type=float, default=30, help="Complete-round deadline in seconds"
    )
    parser.add_argument("--mode", choices=("observe", "enforce"), default="observe")
    parser.add_argument(
        "--node-limit", type=float, help="Selected-MDT metadata ops/s per node"
    )
    parser.add_argument(
        "--total-limit", type=float, help="Selected-MDT metadata ops/s across nodes"
    )
    parser.add_argument(
        "--consecutive", type=int, default=3, help="Complete rounds exceeding a limit"
    )
    args = parser.parse_args()
    if not re.fullmatch(r"[1-9][0-9]*", args.job_id):
        parser.error("--job-id must be a numeric allocation leader ID")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.filesystem) or not re.fullmatch(
        r"MDT[0-9a-fA-F]{4}", args.mdt
    ):
        parser.error("Invalid filesystem/MDT name")
    for value in (
        args.interval,
        args.read_timeout,
        args.timeout,
        args.node_limit,
        args.total_limit,
    ):
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error("Intervals and limits must be finite positive numbers")
    if args.samples < 0 or args.consecutive <= 0:
        parser.error("Samples must be nonnegative; consecutive count must be positive")
    if args.command == "sample" and (
        args.nodes or args.node_limit is not None or args.total_limit is not None
    ):
        parser.error("--nodes and thresholds apply to collect, not sample")
    if args.command == "collect" and (
        not args.nodes
        or "" in args.nodes.split(",")
        or len(set(args.nodes.split(","))) != len(args.nodes.split(","))
    ):
        parser.error("collect requires unique --nodes")
    if args.mode == "enforce":
        if args.command != "collect" or (
            args.node_limit is None and args.total_limit is None
        ):
            parser.error("enforce requires collect and an explicit threshold")
        allocation = os.environ.get("SLURM_HET_JOB_ID") or os.environ.get(
            "SLURM_JOB_ID"
        )
        if args.job_id != allocation:
            parser.error("enforce is restricted to this process's Slurm allocation")
    output = Output(
        path=args.log_file,
        common={
            "job_id": args.job_id,
            "filesystem": args.filesystem,
            "mdt": args.mdt,
            "node": os.environ.get("SLURMD_NODENAME") or socket.gethostname(),
            "metric": "metadata_ops",
        },
    )
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        if args.command == "sample":
            sample(args, output)
        else:
            collect(args, output)
    except (
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        OSError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as exc:
        output.emit("error", message=str(exc))
        return 2
    except KeyboardInterrupt:
        output.emit("stopped", reason="SIGINT")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
