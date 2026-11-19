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

"""Host-side Slurm transport and single cancellation authority for the observer."""

import argparse
import json
import math
import os
import selectors
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

# -I excludes even the script directory; this copy resides on node-local storage.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from monitor import Collector, Output


def allocation_id() -> str:
    """Return component zero, never a worker component or job-name selector."""
    leader = (
        os.environ.get("SLURM_HET_JOB_ID")
        or os.environ.get("SLURM_JOB_ID_HET_GROUP_0")
        or os.environ["SLURM_JOB_ID"]
    )
    if not leader.isdecimal() or int(leader) <= 0:
        raise ValueError("Observer requires a numeric Slurm allocation leader")
    return leader


def component_nodes() -> list[list[str]]:
    """Expand allocated hostlists locally via scontrol, once per component."""
    size = int(os.environ.get("SLURM_HET_SIZE", "1"))
    if size < 1:
        raise ValueError("Invalid SLURM_HET_SIZE")
    groups = []
    for group in range(size):
        key = (
            f"SLURM_JOB_NODELIST_HET_GROUP_{group}"
            if "SLURM_HET_SIZE" in os.environ
            else "SLURM_JOB_NODELIST"
        )
        proc = subprocess.run(
            ["scontrol", "show", "hostnames", os.environ[key]],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        nodes = proc.stdout.split()
        if not nodes:
            raise ValueError(f"Empty hostlist for {key}")
        groups.append(nodes)
    flattened = [node for nodes in groups for node in nodes]
    if len(flattened) != len(set(flattened)):
        raise ValueError("Repeated nodes across components would double-count counters")
    return groups


def sampler_command(
    args: argparse.Namespace, *, group: int, nodes: list[str], source: str
) -> list[str]:
    """Run one host task per node without inheriting training GRES/container options."""
    command = [
        "srun",
        f"--jobid={args.job_id}",
        "--overlap",
        "--exact",
        "--gres=none",
        "--cpus-per-task=1",
        "--cpu-bind=none",
        "--mpi=none",
        "--mem=0",
        f"--nodes={len(nodes)}",
        f"--ntasks={len(nodes)}",
        "--ntasks-per-node=1",
        "--kill-on-bad-exit=1",
        "--input=all",
        "--output=all",
        "--error=all",
        "--chdir=/tmp",
        "--export=ALL",
    ]
    if "SLURM_HET_SIZE" in os.environ:
        command.append(f"--het-group={group}")
    command += [
        "/usr/bin/python3",
        "-I",
        "-B",
        "-u",
        "-c",
        source,
        "sample",
        "--job-id",
        args.job_id,
        "--filesystem",
        args.filesystem,
        "--mdt",
        args.mdt,
        "--interval",
        str(args.interval),
        "--read-timeout",
        str(args.read_timeout),
        "--retry-read-errors",
        "--stop-on-eof",
        "--samples",
        "0",
        "--lctl",
        args.lctl,
    ]
    return command


def transport(args: argparse.Namespace, output: Output) -> None:
    """Supervise per-node streams; a slow node never delays another node's trigger."""
    groups = component_nodes()
    source = Path(__file__).with_name("monitor.py").read_text()
    collectors = {}
    last_seen = {}
    started = time.monotonic()
    ready_written = False
    for nodes in groups:
        for node in nodes:
            node_args = argparse.Namespace(**vars(args), nodes=node, total_limit=None)
            collectors[node] = Collector(node_args, output)
            last_seen[node] = started
    processes = []
    selector = selectors.DefaultSelector()
    buffers = {}
    # srun options inherited from the training launcher must not override this step.
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("SRUN_", "SLURM_GPUS", "SLURM_TRES_", "PYXIS_"))
        and key
        not in {
            "SLURM_CPUS_PER_GPU",
            "SLURM_MEM_PER_GPU",
            "SLURM_GPU_BIND",
            "SLURM_GPU_FREQ",
            "SLURM_EXPORT_ENV",
            "SLURM_CONTAINER",
            "SLURM_LABELIO",
            "SLURM_UNBUFFEREDIO",
        }
    }
    # Each srun broadcasts EOF to its tasks when the coordinator closes the writer.
    stop_reader, stop_writer = os.pipe()
    try:
        for group, nodes in enumerate(groups):
            process = subprocess.Popen(
                sampler_command(args, group=group, nodes=nodes, source=source),
                stdin=stop_reader,
                stdout=subprocess.PIPE,
                env=env,
                start_new_session=True,
            )
            processes.append(process)
            selector.register(process.stdout, selectors.EVENT_READ, group)
            buffers[group] = b""
        while True:
            events = selector.select(timeout=1)
            now = time.monotonic()
            for node, collector in collectors.items():
                timeout = args.timeout if collector.ready else args.startup_timeout
                if now - last_seen[node] > timeout:
                    raise RuntimeError(
                        f"Missing observer report from {node} for {timeout}s"
                    )
            for key, _ in events:
                group = key.data
                chunk = os.read(key.fd, 65536)
                if not chunk:
                    raise RuntimeError(f"Sampler step {group} exited unexpectedly")
                buffers[group] += chunk
                while b"\n" in buffers[group]:
                    line, buffers[group] = buffers[group].split(b"\n", 1)
                    if len(line) > 65536:
                        raise ValueError("Oversized sampler record")
                    record = json.loads(line)
                    node = record["node"]
                    if node not in groups[group]:
                        raise ValueError(
                            "Sampler hostname does not match its Slurm component"
                        )
                    collectors[node].accept(record)
                    last_seen[node] = time.monotonic()
                if len(buffers[group]) > 65536:
                    raise ValueError("Oversized sampler record")
            if not ready_written and all(coll.ready for coll in collectors.values()):
                output.emit(
                    "ready",
                    nodes=len(collectors),
                    mode=args.mode,
                    node_limit=args.node_limit,
                    consecutive=args.consecutive,
                    interval=args.interval,
                )
                args.ready_file.touch()
                ready_written = True
    finally:
        os.close(stop_writer)
        os.close(stop_reader)
        selector.close()
        deadline = time.monotonic() + 5
        for group, process in enumerate(processes):
            try:
                process.communicate(timeout=max(0.01, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                # Signalling a local srun client can cancel the entire allocation.
                output.emit("sampler_shutdown_timeout", group=group)
            finally:
                process.stdout.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("observe", "enforce"), required=True)
    parser.add_argument("--filesystem", required=True)
    parser.add_argument("--mdt", required=True)
    parser.add_argument("--interval", type=float, required=True)
    parser.add_argument("--node-limit", type=float, required=True)
    parser.add_argument("--consecutive", type=int, required=True)
    parser.add_argument("--timeout", type=float, required=True)
    parser.add_argument("--startup-timeout", type=float, required=True)
    parser.add_argument("--read-timeout", type=float, required=True)
    parser.add_argument("--lctl", required=True)
    parser.add_argument("--log-file", type=Path, required=True)
    parser.add_argument("--ready-file", type=Path, required=True)
    args = parser.parse_args()
    args.job_id = allocation_id()
    for value in (
        args.interval,
        args.node_limit,
        args.timeout,
        args.startup_timeout,
        args.read_timeout,
        args.consecutive,
    ):
        if not math.isfinite(value) or value <= 0:
            parser.error("Limits, intervals and counts must be finite and positive")
    if args.timeout <= args.interval + args.read_timeout:
        parser.error("Report timeout must exceed interval plus read timeout")
    if not args.ready_file.resolve().is_relative_to("/raid/scratch"):
        parser.error("Readiness file must be node-local under /raid/scratch")
    output = Output(
        path=args.log_file,
        quiet_samples=True,
        common={
            "job_id": args.job_id,
            "filesystem": args.filesystem,
            "mdt": args.mdt,
            "node": socket.gethostname(),
            "metric": "metadata_ops",
        },
    )
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    signal.signal(signal.SIGINT, lambda *_: sys.exit(130))
    try:
        transport(args, output)
    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as exc:
        output.emit("error", message=str(exc), mode=args.mode)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
