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

import argparse
import importlib.util
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "lustre_monitor", Path(__file__).parents[2] / "tools/lustre_monitor/monitor.py"
)
monitor = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = monitor
SPEC.loader.exec_module(monitor)


def snapshot(*, stamp=100, start="1", count=100, extra=""):
    text = (
        f"mdc.ocagas01-MDT000b-mdc-test.md_stats=\nsnapshot_time {stamp} secs.nsecs\n"
        f"start_time {start} secs.nsecs\ngetattr {count} samples [reqs]\n{extra}"
    )
    return monitor.parse_snapshot(text, filesystem="ocagas01", mdt="MDT000b")


class Capture:
    def __init__(self):
        self.events = []

    def emit(self, event, **values):
        self.events.append((event, values))


def collector(*, mode="observe", nodes="a,b"):
    args = argparse.Namespace(
        nodes=nodes,
        job_id="123",
        filesystem="ocagas01",
        mdt="MDT000b",
        timeout=30,
        node_limit=10,
        total_limit=30,
        consecutive=2,
        mode=mode,
    )
    result = monitor.Collector(args, Capture())
    for node in nodes.split(","):
        result.accept(record(node=node, event="ready"))
    return result


def record(*, node, event="sample", seq=1, rate=20):
    return {
        "node": node,
        "event": event,
        "seq": seq,
        "ops_per_second": rate,
        "job_id": "123",
        "filesystem": "ocagas01",
        "mdt": "MDT000b",
        "time": time.time(),
    }


def test_sparse_counters_and_actual_elapsed_time():
    rates = monitor.calculate_rates(
        snapshot(), snapshot(stamp=112, count=160, extra="close 24 samples [reqs]\n")
    )
    assert rates[0]["operation_deltas"] == {"getattr": 60, "close": 24}
    assert rates[0]["ops_per_second"] == 7


@pytest.mark.parametrize(
    "after",
    [
        snapshot(stamp=110, start="2"),
        snapshot(stamp=110, count=99),
        snapshot(stamp=100),
        {},
    ],
)
def test_invalid_intervals(after):
    with pytest.raises(ValueError):
        monitor.calculate_rates(snapshot(), after)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "mdc.other-MDT000b-mdc-test.md_stats=\n",
        "mdc.ocagas01-MDT000b-mdc-test.md_stats=\ngetattr 1 samples [reqs]\n",
    ],
)
def test_invalid_snapshots(text):
    with pytest.raises(ValueError):
        monitor.parse_snapshot(text, filesystem="ocagas01", mdt="MDT000b")


def test_interleaved_nodes_aggregate_matching_rounds():
    coll = collector()
    coll.accept(record(node="a", seq=1, rate=3))
    coll.accept(record(node="a", seq=2, rate=100))
    assert coll.rounds == 0
    coll.accept(record(node="b", seq=1, rate=4))
    assert coll.output.events[-1][1]["ops_per_second"] == 7
    coll.accept(record(node="b", seq=2, rate=5))
    assert coll.output.events[-1][1]["ops_per_second"] == 105


@pytest.mark.parametrize(
    "bad",
    [
        record(node="a", seq=2),
        record(node="foreign"),
        record(node="a", rate=float("nan")),
    ],
)
def test_reject_invalid_reports(bad):
    with pytest.raises(ValueError):
        collector().accept(bad)


def test_observe_never_cancels(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("observe must never execute scancel")

    monkeypatch.setattr(monitor.subprocess, "run", forbidden)
    coll = collector(nodes="a")
    for seq in (1, 2, 3):
        coll.accept(record(node="a", seq=seq))
    assert any(event == "threshold_exceeded" for event, _ in coll.output.events)


def test_enforce_exact_id_after_sustained_threshold(monkeypatch):
    calls = []

    def cancel(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(monitor.subprocess, "run", cancel)
    coll = collector(mode="enforce", nodes="a")
    coll.accept(record(node="a"))
    assert not calls
    with pytest.raises(SystemExit) as exc:
        coll.accept(record(node="a", seq=2))
    assert exc.value.code == 3
    assert calls == [["scancel", "123"]]
    assert coll.output.events[-2][0] == "threshold_exceeded"


def test_below_threshold_resets_streak():
    coll = collector(nodes="a")
    for seq, rate in enumerate([20, 0, 20], start=1):
        coll.accept(record(node="a", seq=seq, rate=rate))
    assert coll.over == 1
    assert not any(event == "threshold_exceeded" for event, _ in coll.output.events)


def test_sampler_recovers_from_failed_reads(monkeypatch, capsys):
    reads = iter(
        [
            snapshot(),
            subprocess.TimeoutExpired("lctl", 5),
            RuntimeError("lctl failed (1): temporary error"),
            snapshot(stamp=130, count=160),
        ]
    )

    def read_counters(args):
        result = next(reads)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(monitor, "read_counters", read_counters)
    output = Capture()
    monitor.sample(
        argparse.Namespace(
            samples=1, interval=0, retry_read_errors=True, stop_on_eof=False
        ),
        output,
    )
    assert [event for event, _ in output.events] == ["ready", "sample", "complete"]
    recovered = output.events[1][1]
    assert recovered["seq"] == 1
    assert recovered["ops_per_second"] == 2
    assert recovered["clients"][0]["seconds"] == 30
    assert capsys.readouterr().err.count("retrying counter read") == 1


def test_cli_sampler_to_collector(tmp_path):
    state = tmp_path / "count"
    state.write_text("0")
    fake = tmp_path / "lctl"
    fake.write_text("""#!/bin/sh
n=$(cat "$COUNTER_FILE")
n=$((n+1))
echo "$n" > "$COUNTER_FILE"
printf 'mdc.ocagas01-MDT000b-mdc-test.md_stats=\nsnapshot_time %s secs.nsecs\nstart_time 1 secs.nsecs\ngetattr %s samples [reqs]\n' "$((n*10))" "$((n*20))"
""")
    fake.chmod(0o755)
    base = [sys.executable, str(SPEC.origin)]
    sampled = subprocess.run(
        base
        + [
            "sample",
            "--job-id",
            "123",
            "--lctl",
            str(fake),
            "--samples",
            "3",
            "--interval",
            "0.01",
        ],
        env={**os.environ, "COUNTER_FILE": str(state)},
        capture_output=True,
        text=True,
        check=True,
    )
    collected = subprocess.run(
        base + ["collect", "--job-id", "123", "--nodes", socket.gethostname()],
        input=sampled.stdout,
        capture_output=True,
        text=True,
        check=True,
    )
    events = [json.loads(line) for line in collected.stdout.splitlines()]
    aggregates = [event for event in events if event["event"] == "aggregate"]
    assert len(aggregates) == 3
    assert all(event["ops_per_second"] == 2 for event in aggregates)
    assert events[-1]["event"] == "complete"


def test_cli_collector_reports_sampler_error():
    error = record(node="a", event="error")
    error["message"] = "lctl failed (2): no matching counters"
    result = subprocess.run(
        [
            sys.executable,
            str(SPEC.origin),
            "collect",
            "--job-id",
            "123",
            "--nodes",
            "a",
        ],
        input=json.dumps(error) + "\n",
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == 2
    logged = json.loads(result.stdout)
    assert logged["event"] == "error"
    assert logged["message"] == f"Sampler a reported error: {error['message']}"


def test_cli_enforce_refuses_foreign_allocation():
    result = subprocess.run(
        [
            sys.executable,
            str(SPEC.origin),
            "collect",
            "--job-id",
            "123",
            "--nodes",
            "a",
            "--mode",
            "enforce",
            "--node-limit",
            "1",
        ],
        env={**os.environ, "SLURM_JOB_ID": "999", "SLURM_HET_JOB_ID": "999"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "restricted to this process" in result.stderr


def test_cli_missing_report_deadline():
    process = subprocess.Popen(
        [
            sys.executable,
            str(SPEC.origin),
            "collect",
            "--job-id",
            "123",
            "--nodes",
            "a",
            "--timeout",
            "0.05",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.wait(timeout=3) == 2
        assert "Timed out" in process.stdout.read()
    finally:
        process.kill()
        process.communicate()


def test_alternating_hot_nodes_do_not_form_a_streak():
    coll = collector()
    coll.args.total_limit = None
    for seq, rates in enumerate([(20, 0), (0, 20), (20, 0)], 1):
        for node, rate in zip(("a", "b"), rates):
            coll.accept(record(node=node, seq=seq, rate=rate))
    assert not any(event == "threshold_exceeded" for event, _ in coll.output.events)
    assert coll.node_over == {"a": 1, "b": 0}


def test_equal_limit_does_not_exceed():
    coll = collector(nodes="a")
    for seq, rate in enumerate([20, 10, 20], 1):
        coll.accept(record(node="a", seq=seq, rate=rate))
    assert not any(event == "threshold_exceeded" for event, _ in coll.output.events)


SLURM_SPEC = importlib.util.spec_from_file_location(
    "lustre_monitor_slurm", Path(SPEC.origin).with_name("slurm.py")
)
slurm = importlib.util.module_from_spec(SLURM_SPEC)
sys.modules[SLURM_SPEC.name] = slurm
SLURM_SPEC.loader.exec_module(slurm)


def live_args(tmp_path, *, mode="observe"):
    return argparse.Namespace(
        job_id="123",
        mode=mode,
        filesystem="ocagas01",
        mdt="MDT000b",
        interval=10,
        read_timeout=5,
        node_limit=8000,
        consecutive=2,
        timeout=5,
        startup_timeout=5,
        ready_file=tmp_path / "ready",
        lctl="/usr/sbin/lctl",
    )


def fake_sampler(tmp_path, *, name, records):
    script = tmp_path / f"{name}.py"
    script.write_text(
        "import json, sys, time\n"
        f"for row in {records!r}:\n"
        "    row['time'] = time.time()\n"
        "    print(json.dumps(row), flush=True)\n"
        "sys.stdin.buffer.read()\n"
    )
    return [sys.executable, str(script)]


def test_shutdown_after_readiness_exits_each_sampler_cleanly(tmp_path, monkeypatch):
    args = live_args(tmp_path, mode="enforce")
    lctl = tmp_path / "lctl"
    lctl.write_text(
        "#!/bin/sh\necho mdc.ocagas01-MDT000b-mdc-test.md_stats=\n"
        "echo 'snapshot_time 100 secs.nsecs'\necho 'start_time 1 secs.nsecs'\n"
    )
    lctl.chmod(0o755)
    args.lctl = str(lctl)
    monkeypatch.setattr(slurm, "component_nodes", lambda: [["a"], ["b"]])
    popen = subprocess.Popen
    processes = []

    def launch_local_sampler(argv, **kwargs):
        assert "--input=all" in argv
        node = "a" if not processes else "b"
        kwargs["env"] = {**kwargs["env"], "SLURMD_NODENAME": node}
        process = popen(
            [sys.executable, *argv[argv.index("/usr/bin/python3") + 1 :]], **kwargs
        )
        processes.append(process)
        return process

    monkeypatch.setattr(slurm.subprocess, "Popen", launch_local_sampler)

    def stop_on_ready(event, **values):
        assert event == "ready" and values["nodes"] == 2
        raise SystemExit(143)  # The coordinator's SIGTERM handler.

    output = Capture()
    monkeypatch.setattr(output, "emit", stop_on_ready)
    with pytest.raises(SystemExit) as exc:
        slurm.transport(args, output)
    assert exc.value.code == 143
    assert [process.returncode for process in processes] == [0, 0]


def test_live_enforce_hot_node_does_not_wait_for_other_component(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(slurm, "component_nodes", lambda: [["a"], ["b"]])
    commands = [
        fake_sampler(
            tmp_path,
            name="a",
            records=[
                record(node="a", event="ready"),
                record(node="a", seq=1, rate=8001),
                record(node="a", seq=2, rate=8100),
            ],
        ),
        fake_sampler(tmp_path, name="b", records=[]),
    ]
    monkeypatch.setattr(
        slurm, "sampler_command", lambda args, **kw: commands[kw["group"]]
    )

    def cancel(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(slurm.subprocess, "run", cancel)
    output = Capture()
    with pytest.raises(SystemExit) as exc:
        slurm.transport(live_args(tmp_path, mode="enforce"), output)
    assert exc.value.code == 3
    assert calls == [["scancel", "123"]]
    trigger = [
        values for event, values in output.events if event == "threshold_exceeded"
    ]
    assert trigger[0]["triggering_nodes"] == ["a"]


def test_live_observe_missing_reports_is_error_not_zero(tmp_path, monkeypatch):
    monkeypatch.setattr(slurm, "component_nodes", lambda: [["a"]])
    command = fake_sampler(
        tmp_path, name="a", records=[record(node="a", event="ready")]
    )
    monkeypatch.setattr(slurm, "sampler_command", lambda *a, **kw: command)
    output = Capture()
    args = live_args(tmp_path)
    args.timeout = 0.05
    with pytest.raises(RuntimeError, match="Missing observer report from a"):
        slurm.transport(args, output)
    assert (tmp_path / "ready").exists()
    assert not any(event == "aggregate" for event, _ in output.events)


def test_enforce_persistent_read_failure_reaches_report_timeout(tmp_path, monkeypatch):
    args = live_args(tmp_path, mode="enforce")
    args.timeout = 0.3
    args.interval = 0.02
    fake_lctl = tmp_path / "lctl"
    calls = tmp_path / "reads"
    fake_lctl.write_text(
        '#!/bin/sh\necho read >> "$CALLS"\n'
        'if [ -e "$BASELINE" ]; then exit 1; fi\ntouch "$BASELINE"\n'
        "echo mdc.ocagas01-MDT000b-mdc-test.md_stats=\n"
        "echo 'snapshot_time 100 secs.nsecs'\necho 'start_time 1 secs.nsecs'\n"
    )
    fake_lctl.chmod(0o755)
    args.lctl = str(fake_lctl)
    monkeypatch.setenv("CALLS", str(calls))
    monkeypatch.setenv("BASELINE", str(tmp_path / "baseline"))
    monkeypatch.setenv("SLURMD_NODENAME", "a")
    monkeypatch.setattr(slurm, "component_nodes", lambda: [["a"]])
    sampler_command = slurm.sampler_command

    def local_command(args, **kwargs):
        argv = sampler_command(args, **kwargs)
        return [sys.executable, *argv[argv.index("/usr/bin/python3") + 1 :]]

    monkeypatch.setattr(slurm, "sampler_command", local_command)
    output = Capture()
    with pytest.raises(RuntimeError, match="Missing observer report from a for 0.3s"):
        slurm.transport(args, output)
    assert args.ready_file.exists()
    assert len(calls.read_text().splitlines()) >= 3
    assert [event for event, _ in output.events] == ["ready"]


def test_live_duplicate_sampler_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(slurm, "component_nodes", lambda: [["a"]])
    command = fake_sampler(
        tmp_path, name="a", records=[record(node="a", event="ready")] * 2
    )
    monkeypatch.setattr(slurm, "sampler_command", lambda *a, **kw: command)
    with pytest.raises(ValueError, match="Duplicate sampler"):
        slurm.transport(live_args(tmp_path), Capture())


def test_allocation_uses_heterogeneous_leader(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "456")
    monkeypatch.setenv("SLURM_JOB_ID_HET_GROUP_0", "123")
    monkeypatch.delenv("SLURM_HET_JOB_ID", raising=False)
    assert slurm.allocation_id() == "123"
    monkeypatch.setenv("SLURM_HET_JOB_ID", "123")
    assert slurm.allocation_id() == "123"


@pytest.mark.parametrize("probe_status", [0, 1])
@pytest.mark.parametrize("mode", ["", "enforce"])
def test_missing_counters_at_startup(tmp_path, probe_status, mode):
    lctl = tmp_path / "lctl"
    lctl.write_text(
        '#!/bin/sh\nprintf "%s\\n" "$@" > "$PROBE_ARGS"\n' + f"exit {probe_status}\n"
    )
    lctl.chmod(0o755)
    arguments = tmp_path / "args"
    result = subprocess.run(
        [
            "bash",
            "-euc",
            'source "$1"; lustre_monitor_start; '
            'echo "starting Ray: $LUSTRE_MONITOR_MODE"',
            "test",
            str(Path(SPEC.origin).with_name("slurm.sh")),
        ],
        env={
            "PATH": os.environ["PATH"],
            "PROBE_ARGS": str(arguments),
            "LUSTRE_MONITOR_LCTL": str(lctl),
            **({"LUSTRE_MONITOR_MODE": mode} if mode else {}),
        },
        capture_output=True,
        text=True,
        timeout=10,
    )
    pattern = "mdc.ocagas01-MDT000b-*.md_stats"
    assert arguments.read_text().splitlines() == ["get_param", "-N", "mdc.*.md_stats"]
    assert pattern in result.stderr
    if mode == "enforce":
        assert result.returncode == 1
        assert not result.stdout
    else:
        assert result.returncode == 0
        assert result.stdout.splitlines() == ["starting Ray: off"]


@pytest.mark.parametrize(
    "counters,filesystem,mdt,override,expected",
    [
        ("ochsgs01-MDT0000\nocagas01-MDT000b", "ocagas01", "MDT000b", "", "enforce"),
        ("ochsgs01-MDT000b", "ochsgs01", "MDT000b", "", "observe"),
        ("ocagas01-MDT0000", "ocagas01", "MDT0000", "", "observe"),
        ("ochsgs01-MDT0000", "ocagas01", "MDT000b", "", "off"),
        ("ocagas01-MDT000b", "nosuchfs", "MDT000b", "", "off"),
        ("ocagas01-MDT000b", "ocagas01", "MDT0000", "", "off"),
        ("ocagas01-MDT000b", "ocagas01", "MDT000b", "observe", "observe"),
        ("ochsgs01-MDT0000", "ochsgs01", "MDT0000", "enforce", "enforce"),
        ("ocagas01-MDT000b", "ocagas01", "MDT000b", "off", "off"),
    ],
)
def test_cluster_default_mode(tmp_path, counters, filesystem, mdt, override, expected):
    lctl = tmp_path / "lctl"
    lctl.write_text('#!/bin/sh\nprintf "%s\\n" "$COUNTERS"\n')
    lctl.chmod(0o755)
    result = subprocess.run(
        [
            "bash",
            "-euc",
            'source "$1"; lustre_monitor_select_mode; echo "$LUSTRE_MONITOR_MODE"',
            "test",
            str(Path(SPEC.origin).with_name("slurm.sh")),
        ],
        env={
            "PATH": os.environ["PATH"],
            "COUNTERS": "\n".join(
                f"mdc.{name}-mdc-test.md_stats" for name in counters.splitlines()
            ),
            "LUSTRE_MONITOR_FILESYSTEM": filesystem,
            "LUSTRE_MONITOR_MDT": mdt,
            "LUSTRE_MONITOR_LCTL": str(lctl),
            "LUSTRE_MONITOR_MODE": override,
        },
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    assert result.stdout.strip() == expected


@pytest.mark.parametrize(
    "mode,rc,cancelled",
    [("enforce", 2, True), ("enforce", 3, False), ("observe", 2, False)],
)
def test_shell_supervisor_failure_policy(tmp_path, mode, rc, cancelled):
    for name, content in {
        "uv": f"#!/bin/sh\nexit {rc}\n",
        "scancel": '#!/bin/sh\nprintf "%s\\n" "$*" >> "$CANCEL_RECORD"\n',
    }.items():
        executable = tmp_path / name
        executable.write_text(content)
        executable.chmod(0o755)
    receipt = tmp_path / "cancellations"
    result = subprocess.run(
        ["bash", str(Path(SPEC.origin).with_name("slurm.sh"))],
        env={
            **os.environ,
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "LUSTRE_MONITOR_MODE": mode,
            "LUSTRE_MONITOR_ALLOY": "0",
            "LUSTRE_MONITOR_DIR": str(tmp_path),
            "LUSTRE_MONITOR_JOB_ID": "123",
            "SLURM_JOB_ID": "123",
            "SLURM_HET_JOB_ID": "123",
            "CANCEL_RECORD": str(receipt),
        },
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == rc, result.stderr
    assert receipt.exists() == cancelled
    if cancelled:
        assert receipt.read_text() == "123\n"


def test_shell_normal_shutdown_does_not_cancel(tmp_path):
    cache = tmp_path / "uv-cache"
    cache.mkdir()
    (cache / "entry").touch()
    for name in ("events.jsonl", "alloy.log"):
        (tmp_path / name).write_text("keep this log")
    fake_uv = tmp_path / "uv"
    fake_uv.write_text(
        '#!/bin/bash\ntrap "exit 143" TERM\ntouch "$CHILD_READY"\nwhile :; do sleep 0.1; done\n'
    )
    fake_uv.chmod(0o755)
    fake_cancel = tmp_path / "scancel"
    fake_cancel.write_text('#!/bin/sh\ntouch "$CANCEL_RECORD"\n')
    fake_cancel.chmod(0o755)
    ready = tmp_path / "child-ready"
    receipt = tmp_path / "cancelled"
    process = subprocess.Popen(
        ["bash", str(Path(SPEC.origin).with_name("slurm.sh"))],
        env={
            **os.environ,
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "LUSTRE_MONITOR_MODE": "enforce",
            "LUSTRE_MONITOR_ALLOY": "0",
            "LUSTRE_MONITOR_DIR": str(tmp_path),
            "LUSTRE_MONITOR_JOB_ID": "123",
            "SLURM_JOB_ID": "123",
            "SLURM_HET_JOB_ID": "123",
            "CANCEL_RECORD": str(receipt),
            "CHILD_READY": str(ready),
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 5
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert ready.exists()
        process.terminate()
        stdout, stderr = process.communicate(timeout=12)
        assert process.returncode == 143, (stdout, stderr)
        assert not receipt.exists()
        assert not cache.exists()
        for name in ("events.jsonl", "alloy.log"):
            assert (tmp_path / name).read_text() == "keep this log"
    finally:
        if process.poll() is None:
            process.kill()
        process.communicate()
