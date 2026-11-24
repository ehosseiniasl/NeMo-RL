# Internal GitLab CI

Internal GitLab CI is separate from the GitHub Actions levels in `docs/ci-cd.md`.
Merge request pipelines run lint checks and one test bridge through `nemo-ci`.
The pipeline runs the existing unit/functional suite and `nt4_mr_smoke`, sharing
one RL checkout and private image scoped to the MR. Builds use the target
branch and prior MR image as cache sources. Pushes to `nt4-posttraining`
refresh its RL image. Pushes to branches with an open MR use the MR pipeline,
avoiding duplicate runs.

## NeMo-RL merge-request tests

Merge request test jobs are configured in `tests/ci/rl_mr_test_configs.yml`.
They run the changed-file unit-test shards plus the SingleController 1, 2, and
3 functional suites. Each functional suite reserves a four-GPU node and uses
the NeMo-Gym runtime. Unit shards run only when the MR changes unit-test files;
the functional suites run independently of those file changes.

The suite is selected with `TESTS_TO_RUN_ON_THIS_COMMIT=rl_mr_unit`, and the
cluster is selected with `RL_MR_TEST_CLUSTER_REGEX`. The same MR bridge selects
`POSTTRAINING_SCRIPT_SUITE=nt4_mr_smoke` and keeps `TEST_NT4=False` so unit and
functional jobs remain enabled. Both test families gate the calling pipeline.
The post-training bridge uses `TEST_NT4=True` downstream to select its own suite.

### Run the MR suites from a branch

Open **Build > Pipelines > Run pipeline**, select the branch to test, and set
`TEST_RL_MR=True`. Leave `TEST_NT4=False`. The `rl_tests_manual` bridge runs the
same changed-file unit shards, three functional suites, and `nt4_mr_smoke` suite
as MR pipelines, using the selected branch's exact commit and tracked submodules.
No open MR is required. Unit shards retain their changed-file selection relative
to `origin/main`; this does not enable every unit test.

The default test cluster is AWS CMH (`aws_cmh_slurm_1`). To select OCI AGA,
override both variables when launching a pipeline:

```text
RL_MR_TEST_CLUSTER=oci_aga_slurm_1
RL_MR_TEST_CLUSTER_REGEX=/oci_aga_slurm_1/
```

These defaults live in the branch's `.gitlab-ci.yml`. Ordinary MR pipelines
retain their source branch's defaults until it incorporates this change;
merged-results pipelines can include target-branch changes. Project or group
variables with these names override the branch defaults.

The same opt-in is accepted by the Pipelines API, pipeline trigger tokens, and
upstream multi-project pipelines. For an API launch:

```bash
curl --fail-with-body --request POST \
  --header "PRIVATE-TOKEN: $GITLAB_TOKEN" \
  --form 'ref=your-branch' \
  --form-string 'variables[][key]=TEST_RL_MR' \
  --form-string 'variables[][value]=True' \
  'https://gitlab-master.nvidia.com/api/v4/projects/200769/pipeline'
```

Branch runs use `branch-$CI_COMMIT_REF_SLUG` as their image/cache ref, reading
cache from the default branch and prior builds of the selected branch. Their
build resource group uses `RL_BUILD_RESOURCE_ID=branch-$CI_COMMIT_REF_SLUG`,
so builds of the same branch serialize and different branches have separate
locks. Actual MR builds retain their MR IID. Branch runs do not participate
in MR supersession. The downstream `rl-nt4-ci` branch in `nemo-ci`
must include the guard that limits `cancel_superseded_rl_pipelines` to runs with
a nonempty `RL_MR_IID`. To validate an unmerged `nemo-ci` companion, set
`NEMO_CI_REF` to its branch. The default remains `rl-nt4-ci`.

`TEST_IMAGE` and `TEST_SQSH_FILE` can select a prebuilt image as in MR pipelines.
Set both `TEST_RL_MR=True` and `TEST_NT4=True` to run the MR suites and nightly
post-training tests from one RL pipeline. Leave `POSTTRAINING_SCRIPT_SUITE` at
its `nt4_nightly` default to include the full nightly suite. The parent starts
one `nemo-ci` pipeline at the selected RL commit. It builds and imports one
RL-Gym image shared by unit shards, functional tests, `nt4_mr_smoke`, and the
selected nightly suite. Every group must succeed for the parent to pass.
MR smoke tests retain `normal` QoS and nightly tests retain `short`.

| `TEST_RL_MR` | `TEST_NT4` | Branch pipeline tests |
|---|---|---|
| `True` | `False` | MR unit shards, functional tests, and smoke tests |
| `False` | `True` | Selected post-training suite, defaulting to nightly |
| `True` | `True` | Both groups in one nemo-ci pipeline using one RL-Gym image |

Both MR-only and combined branch runs forward image, scripts-ref, filter, and
cluster options explicitly. The MR bridge keeps `nt4_mr_smoke` fixed, including
when the Run Pipeline form submits its default `POSTTRAINING_SCRIPT_SUITE=nt4_nightly`.
In combined mode, that variable selects the additional nightly suite; the smoke
suite remains enabled. `TEST_IMAGE` selects the shared RL-Gym Docker image,
and `TEST_SQSH_FILE` selects a shared existing squashfs. Without either override,
combined runs build one RL-Gym image and import it once.

## Post-training script suites

Nightly and manually selected post-training suites are configured in
`tests/ci/posttraining_script_suites.yml`. Add each launcher under the desired
suite's `tests` list with a stable job name and repository-relative script path.
The suite defines its Post-Training repository and default ref, cluster, Slurm
account, partition, QoS, and launcher overrides. The `nt4_mr_smoke` suite runs
on merge requests; `nt4_nightly` remains scheduled or manually selected.

Use `POSTTRAINING_SCRIPT_SUITE` to select a suite and `POSTTRAINING_REF` to
override its configured Post-Training branch or tag. Changes to the shared
manifest schema or dynamic job generator belong in `nemo-ci`; adding a script
to an existing suite only requires an update to this manifest.

A test can opt into golden checks with a `golden` mapping. `file` is relative
to the selected Post-Training checkout, so the launcher and baseline come from
the same revision. The 19-node MIMO test checks losses and token counts at
all 120 steps with `rtol: 0.05` and `atol: 0.0`. The original `nm4-ci` golden
uses keys 0–119; `step_offset: 1` aligns them with runtime steps 1–120.
Default selected metrics are `loss`,
`mtp/mtp_1_loss`, `mtp/mtp_2_loss`, `valid_tokens`, and `policy_time`. Each
test can replace that selection with `golden.metrics`, for example
`metrics: [loss, grad_norm]`. Existing baseline `lm_loss` keys are read as
`loss` for compatibility; new artifacts use the current metric names.

The checker uses `abs(actual - expected) <= atol + rtol * abs(expected)`.
Missing steps or metrics, conflicting TensorBoard records, nonfinite values,
and out-of-tolerance values fail the job. `_run_info` is baseline metadata;
other logged metrics without golden values are not compared. Optional
`metric_tolerances` entries override `rtol` and/or `atol` for a named golden
metric. A metric can set `last_n_steps` to compare one arithmetic mean over
its final N golden steps against the same actual steps, after applying the
step offset. For `policy_time`, `last_n_steps: 30` compares golden keys 90–119
with actual training steps 91–120 at `rtol: 0.05`. All other metrics retain
5% per-step checks over all 120 steps. The tail must have N contiguous points;
missing or nonfinite actual tail values fail. Extra actual steps do not shift
the checked interval. `last_n_steps` cannot be combined with nondefault
`skip_first_steps` or `window_size`; those remain available for rolling checks.
Tests without `golden` keep their existing completion-only checks.
The `posttraining_golden/` job artifacts contain the baseline, resolved check
configuration, source/container provenance, exported metrics, and comparison
report. The check runs after successful training and gates pipeline success.

Each `metric_tolerances` entry can optionally set `allowed_failures` (a
nonnegative integer, default 0). This permits that many out-of-tolerance
comparisons for that metric; rolling windows each count separately. Missing
or nonfinite data remains a hard failure regardless of the allowance. The
MIMO test currently keeps `allowed_failures: 0` for timing. Per-metric failure
counts, allowances, and final status are recorded in `report.json`.

Reviewed run values are also uploaded under
`posttraining_golden/reviewed_metrics/nm4_fullgeneralist_19n_aga_mimo_mxfp8_512k.json`.
The name comes from the launcher filename without `launch_` or `.sh`. This
artifact uses native runtime step numbers and selected current metric names,
including `loss`. Every exported scalar remains in `actual.json`.

If `golden.file` is absent, successful training produces the script-named
artifact as a candidate golden. All selected metric values must be present
and finite, and satisfy the configured coverage/window requirements. The
report marks `baseline_created: true` and `comparison_performed: false`;
no reference comparison occurred and no source file is written. An existing
but invalid or incomplete baseline fails instead of creating a replacement.

The CI bridge targets `nemo-ci` branch `rl-nt4-ci`. The suite uses the
upstream `post-training/pipeline` repository at `nm4-ci` and its original
golden file. Container and test-selection settings use the normal pipeline
defaults unless explicitly overridden when launching a pipeline.

### Manually run post-training scripts

To run the suite from GitLab, open **Build > Pipelines > Run pipeline** and
select a branch that contains this GitLab CI configuration. While validating
an MR, select its source branch; after the change merges, select
`nt4-posttraining`. Set `TEST_NT4=True` and start the pipeline. Without that
opt-in, the pipeline does not launch post-training tests. The pipeline forwards
the suite settings to the `rl-nt4-ci` pipeline in `nemo-ci`; each selected
script runs as its own downstream job. The test pipeline sets `TEST_NT4=True`
downstream, which keeps the regular RL test matrices out of this run.
Pipelines created through GitLab's Pipelines API can select this path with
`TEST_NT4=True`, or the combined MR suites with `TEST_RL_MR=True`.

### Schedule post-training scripts

Create a pipeline schedule on the `nt4-posttraining` branch and add the
`TEST_NT4=True` variable. Schedules on other refs, and schedules without this
opt-in, do not create the post-training pipeline. Scheduled runs use
`RL_REF=nt4-posttraining` and forward their schedule source to `nemo-ci`.
Promotion is separately disabled by default; add `PROMOTE_RL_SQSH=True` to the
schedule variables to allow the tested squashfs to be promoted after the test
pipeline succeeds and the existing Nemo-CI cluster checks pass.

To also build and run the suite on H100, add `RL_H100_BUILD=True` to the schedule
variables. The `rl_posttraining_scripts_h100` job then runs in parallel with the
default job on `cw_dfw` and runs the `nt4_h100_smoke` suite (dense tests only; MXFP8
and sparse attention need Blackwell). Builds use `coreai_dlalgo_ci` and the tests
run under `nemotron_sw_post`. It never promotes the squashfs. The H100 image is built with `RL_EXTRA_BUILD_ARGS` (`TORCH_CUDA_ARCH_LIST=9.0`, `NVTE_CUDA_ARCHS=90`) so the source-built CUDA extensions target sm_90. Use `RL_H100_TEST_REGEX` to select which generated test jobs run
there.

The GitLab pipeline variables are:

| Variable | Default | Purpose |
|---|---|---|
| `NEMO_CI_REF` | `rl-nt4-ci` | Downstream `nemo-ci` ref; override to validate an unmerged companion branch |
| `TEST_RL_MR` | `False` | Run MR suites from a branch; also set `TEST_NT4=True` to include nightly post-training tests |
| `TEST_NT4` | `False` | Set to `True` to enable the manual UI, API, or scheduled Post-Training suite bridge |
| `PROMOTE_RL_SQSH` | `False` | Set to `True` on a schedule to allow promotion of the tested NT4 squashfs |
| `RL_H100_BUILD` | `False` | Set to `True` to also build and run the post-training suite on H100 (`cw_dfw`) in parallel |
| `RL_H100_TEST_REGEX` | `NONE` | Regex for selecting generated test job names on the H100 run; `NONE` runs every script in the suite |
| `POSTTRAINING_SCRIPT_SUITE` | `nt4_nightly` | Suite key from `tests/ci/posttraining_script_suites.yml` |
| `TEST_REGEX_ON_THIS_COMMIT` | `NONE` | Regex for selecting generated test job names; `NONE` runs every script in the suite |
| `POSTTRAINING_REF` | _(suite default)_ | Optional branch or tag override for the Post-Training scripts repository |
| `TEST_SQSH_FILE` | _(empty)_ | Optional prebuilt sqsh filename in the shared directory, or a full path |

To run only CLEVR, set `TEST_REGEX_ON_THIS_COMMIT` to
`/.*nt4_clevr_4n_aga_mxfp8_cp4_2k.*/`. The pattern matches the generated
downstream job name. For another script, use a regex that matches its generated
job name.

To reuse a prebuilt container, set `TEST_SQSH_FILE` to its filename in the
cluster's shared sqsh directory or provide its full path. Leave it blank to use
the pipeline's default RL-Gym image.

## NT4 dense/sparse MIMO validation

`nt4_mr_smoke` runs dense and sparse CLEVR SFT (5 nodes each) and CLEVR
RL (9 nodes each), with 10 optimizer steps per test. `nt4_nightly` includes
dense and sparse production SFT (19 nodes each), with 20 steps. The existing
120-step 19-node nightly test and all other nightly entries remain registered.
No 36-node validation recipe is registered.

Scripts and recipe overlays live in `post-training/pipeline` on `nm4-ci`.
The downstream runner overlays this MR's exact RL SHA and tracked submodules;
it must not train with the pipeline repository's pinned `nemo_rl` submodule.
Set `POSTTRAINING_REF` to a scripts feature branch to validate both MRs before
merging. For API validation, use `TEST_NT4=True` and select
`POSTTRAINING_SCRIPT_SUITE=nt4_mr_smoke`; filter `nt4_nightly` to the two
`nt4_generalist_19n_mimo_.*_sft` jobs when validating only this addition.

Pass criteria are completion of the requested steps, a clean driver exit,
and finite loss/reward metrics. Checkpointing is disabled: these jobs do not
assert save/restart correctness or exact reward/convergence parity. Artifacts
record the code revisions, container, staged recipes, logs and W&B run.

### MR image and source selection

The combined MR bridge targets nemo-ci `rl-nt4-ci` and uses the scripts from
Post-Training `nm4-ci`. It selects `BUILD_MODULE_REGEX=/^rl$/` and
`USE_GYM_CONTAINER=False` to build and import a pipeline-specific RL image.
Unit/functional and post-training jobs share this image and the exact RL
checkout, including tracked submodules. Both test families gate the RL MR.

`TEST_IMAGE` and `TEST_SQSH_FILE` default to empty, so MR CI builds its image
from the current RL revision. Set either variable explicitly only when testing
a prebuilt image. Manual/nightly post-training pipelines retain their Gym
image default.

## NM4 full-scale overfitting convergence tests

`nt4_nightly` registers `nt4_overfit_mmlongbench_19n` and
`nt4_overfit_jsonl_19n`. Their launchers, recipe overlays, and dataset YAMLs
live in `post-training/pipeline` under
`SFT/scripts/nm4_ci/` and `SFT/nemotron-4-nano/vlm/configs/validation/`.
The suite defaults to `POSTTRAINING_REF=nm4-ci`. Merge this NeMo-RL registration
first, then merge the pipeline launchers into `nm4-ci`; the new tests can run
once both changes are present. The CI runner mounts its exact NeMo-RL checkout
into the container;
the pipeline submodule pin does not select the training code for these jobs.

Both workloads reserve 19 AGA nodes (3+16, 76 GPUs), with a two-hour maximum.
The shared validation launcher stops MMLongBench at step 400 and JSONL at step
500. It checks completed steps and finite final loss. The nemo-ci golden checker
compares `loss`, `mtp/mtp_1_loss`, and `mtp/mtp_2_loss` at that exact step with
`rtol: 0.05` and `atol: 0.0`. Missing or nonfinite values fail the comparison.
The golden values came from earlier 3+8+8-component runs; verify their fit for
the new 3+16-component runs before treating them as stable baselines. The
comparison is two-sided, so a loss more than 5% below its golden also fails.
