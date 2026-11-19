# Lustre metadata monitor

The helper observes client metadata-operation counters for `ocagas01/MDT000b`.
It uses Python's standard library, independently of Ray and training imports.
Host counter sampling and the standalone Alloy → Loki → query path were verified
on AGA (job 1966266 returned all 13 expected records). The `ray.sub` integration
has local tests; multi-node transport and real allocation cancellation still
need a cluster smoke test.

## ray.sub integration

Direct Slurm `ray.sub` jobs, including SFT launches, select their default mode
on the allocated batch node. If its Lustre client exposes a metadata counter for
`ocagas01/MDT000b` (the AGA target), the default is `enforce`. Otherwise the
default is `observe`. To override this choice, set the mode explicitly, for example:

```bash
export LUSTRE_MONITOR_MODE=enforce
```

Explicit `off` skips loading the observer. All other modes, including automatic
selection, require a readable `$SUBMIT_DIR/tools/lustre_monitor/slurm.sh`.
Before starting the observer, the batch host
lists local counter names with `lctl get_param -N 'mdc.*.md_stats'` and checks for
the configured filesystem and MDT. To observe on another filesystem, set
`LUSTRE_MONITOR_FILESYSTEM` and `LUSTRE_MONITOR_MDT` to its target. If that
check fails or the configured target is missing, automatic mode and `observe`
log a warning and proceed to Ray with monitoring off, including on AGA.
Only explicit `enforce` makes `ray.sub` print
the counter pattern and exit before it launches the supervisor or Ray.
These settings do not apply to HDE, which
bypasses `ray.sub`. Observer Alloy is independent of existing production training
telemetry: `LUSTRE_MONITOR_ALLOY=0` disables only observer shipping.

| Variable | Default | Purpose |
|---|---|---|
| `LUSTRE_MONITOR_MODE` | `enforce` when the AGA counter is present, otherwise `observe` | `off`, `observe`, or `enforce` |
| `LUSTRE_MONITOR_ALLOY` | `0` | Explicitly enable observer upload with `1` |
| `LUSTRE_MONITOR_NODE_LIMIT` | `8000` | Metadata ops/s on one node; strictly greater triggers |
| `LUSTRE_MONITOR_INTERVAL` | `10` | Seconds between counter reads |
| `LUSTRE_MONITOR_CONSECUTIVE` | `2` | Consecutive over-limit intervals on the **same node** |
| `LUSTRE_MONITOR_FILESYSTEM` | `ocagas01` | Selected Lustre filesystem |
| `LUSTRE_MONITOR_MDT` | `MDT000b` | Selected metadata target |
| `LUSTRE_MONITOR_TIMEOUT` | `40` | Maximum gap between reports from an initialized sampler |
| `LUSTRE_MONITOR_STARTUP_TIMEOUT` | `180` | Maximum wait for each sampler's first counter read |
| `LUSTRE_MONITOR_READ_TIMEOUT` | `5` | Timeout for each `lctl` invocation |
| `LUSTRE_MONITOR_LCTL` | `/usr/sbin/lctl` | Host counter reader |
| `LUSTRE_MONITOR_ALLOY_BINARY` | unset | Required host executable when shipping is enabled |

The coordinator starts one overlapping host Slurm step per allocation component,
with one task/node, one shared CPU/task, and no GPUs. It covers every component,
including any auxiliary component outside `RAY_HET_COMPONENTS`. Every node must
expose the selected counters and have Python 3.10 or newer at `/usr/bin/python3`
on the host. The coordinator also requires `uv`. It copies the monitor source
into its node-local directory under `/raid/scratch/$USER` and passes the sampler
code to each node through Slurm. Each sampler runs directly in host Python from
`/tmp` with bytecode writes disabled. It creates no working directory or uv cache.
On shutdown, the coordinator removes its own uv cache and keeps the event and
Alloy logs for diagnosis.

`ray.sub` waits for all first counter reads before starting training containers.
Sampling continues through setup, training, and retries. One coordinator processes
node streams independently: a delayed node does not delay a hot node's threshold
check. The rate is an average over the actual snapshot interval; the defaults
mean two consecutive approximately ten-second intervals above 8000, not an
instantaneous measurement or proof of every moment staying above the limit.
A low/equal interval resets that node's streak. Alternating hot nodes do not
combine into a streak.

A trigger is flushed before the coordinator invokes **`scancel <leader-ID>`**.
Cancelling component zero cancels the whole heterogeneous allocation. Slurm sends
SIGCONT, then SIGTERM, and escalates after its configured `KillWait`; do not use
`scancel --signal=KILL`, a single step/component ID, or a job-name selector.
This releases all resources and allows bounded cleanup. It does **not** promise
an emergency checkpoint or a successful training exit. Existing checkpoints
remain the recovery point. See [Slurm scancel documentation](https://slurm.schedmd.com/scancel.html).

Slurm samplers retry failed or timed-out `lctl` commands at the sampling interval.
The first failure in each retry sequence is logged with the node and cause.
Retries do not count as reports. A successful read produces one rate over the
elapsed time since the last good snapshot. After a node is ready, its report
deadline is `LUSTRE_MONITOR_TIMEOUT` (40 seconds by default); before readiness,
the startup timeout applies.

Once the supervisor starts, `ray.sub` waits for every sampler to report ready.
In `enforce`, if the observer fails during this wait, the supervisor logs
`observer_failure` and calls `scancel`. The allocation can end before `ray.sub`
prints `refusing to start Ray`. After startup, invalid counters, resets, dead
samplers, or expired report deadlines can trigger the same cancellation path.
In `observe`, an observer failure before readiness prevents Ray from starting;
after readiness, the job logs the failure and training continues.
Normal job shutdown stops the observer. A failed cancellation is reported;
no user-level watchdog can guarantee enforcement if Slurm itself is unavailable.

Each node's `node_sample` and single-node `aggregate` records are written to the
coordinator's rotating `events.jsonl` (8 MiB plus two backups), under its printed
`/raid/scratch/$USER/lustre-monitor-<leader>.*` path. These are **per-node** rates,
not a synchronized allocation-wide aggregate. Only readiness, threshold and error
messages go to the batch output. There are no periodic shared-file writes,
directory scans, or shared-file coordination added by the observer. Without
shipping, detailed history is bounded and node-local; the threshold reason also
appears in the existing job output. Slurm accounting alone will generally show a
user cancellation, not a special Lustre reason: search for `threshold_exceeded`
or `observer_failure` to distinguish them.

For optional shipping, set `LUSTRE_MONITOR_ALLOY=1`,
`LUSTRE_MONITOR_ALLOY_BINARY`, and host-readable `LOKI_PUSH_URL`, `LOKI_CA_FILE`,
`LOKI_CERT_FILE`, `LOKI_KEY_FILE`. A single Alloy instance on the coordinator tails
the local event log with local state and bounded shutdown. Its port is 12349,
separate from training Alloy. Failed uploader startup prevents observer startup;
uploader death later warns while local observation continues. Delivery is not
guaranteed by process liveness; query Loki to confirm. No certificate is needed
when observer Alloy is off, even if certificate paths are set in the environment.
The standalone smoke test checks certificates only when `TEST_ALLOY=1`.
Training log export has its own opt-in: setting a nonempty `LOKI_PUSH_URL`.
Its bundled Alloy config checks the three mTLS files; a custom `ALLOY_CONFIG`
supplies its own authentication.

## One-node observation test

From the root of a checkout on the AGA frontend, outside an existing allocation,
package the four files used by the smoke test and launch it:

```bash
test_dir=$(mktemp -d /tmp/lustre-monitor-test.XXXXXX)
archive="$test_dir/lustre-monitor-test.tar.gz"
COPYFILE_DISABLE=1 tar -czf "$archive" -C tools lustre_monitor/{monitor.py,loki.alloy,test_job.sh,test_node.sh}
bash tools/lustre_monitor/test_job.sh "$archive"
```

The launcher requests one node for five minutes. Override the AGA defaults with
`TEST_ACCOUNT` (default `nemotron_n4_post`), `TEST_PARTITION` (`batch`),
`TEST_QOS` (`short`), and `TEST_GPUS_PER_NODE` (`4`). The counters do
not use the GPUs. The small archive streams over Slurm stdin and is unpacked
under a unique `/raid/scratch/$USER/lustre-monitor-<job-id>.*` directory. The test
requires Python 3.10 or newer at `/usr/bin/python3` on the compute node and
runs `uv` in offline mode.
It runs six ten-second sampling intervals and releases the allocation on exit.
No dataset reads, synthetic Lustre load, or scheduler cancellations are performed.

Expected output: six `aggregate` JSON records with `reporting_nodes=1`,
`expected_nodes=1`, and a final `complete` record with `rounds=6`, followed by
`Probe exit=0`. Rates of zero on an idle node are valid. Return the job ID,
aggregate/completion records, and any errors. Raw counter snapshots stay in
memory. Rotating JSON logs remain on the compute node, not the frontend.

## Optional Alloy/Loki test

The first test can omit telemetry. For another explicit run with remote upload,
replace the example values with your approved Loki endpoint and paths accessible
from the compute node. Run from the same checkout and shell as the first test:

```bash
export TEST_ALLOY=1
export ALLOY_BINARY=/path/to/alloy
export LOKI_PUSH_URL=https://loki.example.org/loki/api/v1/push
export LOKI_CA_FILE=/path/to/ca.crt
export LOKI_CERT_FILE=/path/to/client.crt
export LOKI_KEY_FILE=/path/to/client.key
bash tools/lustre_monitor/test_job.sh "$archive"
```

The test validates its separate `loki.alloy` config, starts one Alloy process, and tails
only the collector JSON file. State, offsets, and logs stay under `/raid/scratch`.
It provides a bounded shutdown drain, but abrupt termination or failed delivery
can lose records. An Alloy process being alive does not prove remote ingestion.

In your authorized Loki query UI, replace JOB_ID and query:

```logql
{log_kind="lustre-metadata", job_id="JOB_ID"} | json | event="aggregate"
```

Also query `event="complete"` and `event="error"`. This uses a separate service
label (`nemo-rl-lustre-monitor`) and does not include the existing APS filename
compatibility labels. Loki API query access is verified with the test certificates;
retention and visibility in APS-specific viewers still need verification. Existing training Alloy configuration is unchanged.

## Helper interface

Run with `uv run --no-project --no-config --offline --python /usr/bin/python3 monitor.py --help`.
Set `UV_CACHE_DIR` to node-local storage before invoking uv.

- `sample --job-id ID`: reads counters every `--interval` seconds (10), for a
  `--samples` intervals (6); `0` runs until stopped. Emits flushed JSON lines on stdout.
- `collect --job-id ID --nodes node-a,node-b`: consumes those JSON lines on stdin.
  Exactly one sampler per expected hostname is required. Samples are matched by
  sequence number; up to four rounds may be buffered for staggered arrivals.
  Slurm stdout used as input must not have task prefixes or unrelated text.
- `--filesystem` and `--mdt` explicitly select the scope. All samplers and their
  collector must agree, including the same allocation leader `--job-id`.
- `--log-file /raid/scratch/.../events.jsonl` writes a local spool capped at
  approximately 24 MiB (8 MiB active plus two backups); stdout remains a stream.
  Use a unique file per process/job. Slow/failed shipping may lose rotated logs.
- `--mode observe` is the default. Optional `--node-limit` and `--total-limit`
  record threshold events without cancelling. `--consecutive` defaults to three
  complete rounds above a threshold on the same node or the total; one low round resets
  the corresponding streak. The `ray.sub` adapter explicitly selects two intervals.
- `--mode enforce` is collector-only, requires explicit positive thresholds,
  and requires `--job-id` to match its Slurm allocation environment. It invokes
  `scancel ID` with an exact argument vector, never a job-name selector. It logs
  the trigger first, and logs the cancellation result if still alive afterward.
  Do not enable enforcement in the initial test. This is not an HDE adapter.
- `--timeout` (30 seconds) bounds waiting for a complete round and sample age;
  configure it above sampling interval plus startup skew. The one-node test uses
  40 seconds. Missing reports, resets, malformed input, stale samples or failing
  counter reads exit nonzero instead of fabricating zero activity. Such failures
  do not themselves issue `scancel`; the `ray.sub` supervisor cancels on observer
  failure in enforcement mode. No runtime restart/rebaseline is automatic.

Per-node counts include all processes using the selected client, not just the
job. They are metadata operations, not exact server or wire RPCs. Aggregate rates
sum per-client rates over each client's actual snapshot interval. Sample-time
alignment and node clock synchronization matter for comparisons. Rates from a
subset of nodes never produce a complete-round aggregate.

Tests cover deltas, sparse counters, resets, topology/sequence errors, staggered
node reports, observation-only behavior, exact-ID cancellation using a stub,
foreign-allocation rejection, deadlines and a mocked end-to-end CLI pipeline.
Real cancellation and multi-node Slurm transport remain unverified. The integration
uses host counters, so container counter access is not required. Standalone Loki
ingestion and querying are verified.
