# Internal GitLab CI

Internal GitLab CI is separate from the GitHub Actions levels in `docs/ci-cd.md`.
Merge request pipelines run lint checks and build a private RL-Gym image through
`nemo-ci`; the image is scoped to the MR and uses the target branch and prior MR
image as cache sources. These builds do not run RL tests. Pushes to protected
branches run lint and refresh that branch's RL-Gym image. Pushes to branches
with an open MR use the MR pipeline, avoiding duplicate runs.

## NeMo-RL merge-request tests

Merge request test jobs are configured in `tests/ci/rl_mr_test_configs.yml`.
They run the changed-file unit-test shards plus the SingleController 1, 2, and
3 functional suites. Each functional suite reserves a four-GPU node and uses
the NeMo-Gym runtime. Unit shards run only when the MR changes unit-test files;
the functional suites run independently of those file changes.

The suite is selected with `TESTS_TO_RUN_ON_THIS_COMMIT=rl_mr_unit`, and the
cluster is selected with `RL_MR_TEST_CLUSTER_REGEX`. The `TEST_NT4` selector
controls the separate post-training test pipeline documented below.

## Post-training script suites

Nightly and manually selected post-training suites are configured in
`tests/ci/posttraining_script_suites.yml`. Add each launcher under the desired
suite's `tests` list with a stable job name and repository-relative script path.
The suite defines its Post-Training repository and default ref, cluster, Slurm
account, partition, QoS, and launcher overrides. These suites are selected by
nemo-ci pipeline variables and do not run on merge requests by default.

Use `POSTTRAINING_SCRIPT_SUITE` to select a suite and `POSTTRAINING_REF` to
override its configured Post-Training branch or tag. Changes to the shared
manifest schema or dynamic job generator belong in `nemo-ci`; adding a script
to an existing suite only requires an update to this manifest.

### Manually run post-training scripts

To run the suite from GitLab, open **Build > Pipelines > Run pipeline** and
select a branch that contains this GitLab CI configuration. While validating
an MR, select its source branch; after the change merges, select
`nt4-posttraining`. Set `TEST_NT4=True` and start the pipeline. Without that
opt-in, the pipeline does not launch post-training tests. The pipeline forwards
the suite settings to the `rl-nt4-ci` pipeline in `nemo-ci`; each selected
script runs as its own downstream job. The test pipeline sets `TEST_NT4=True`
downstream, which keeps the regular RL test matrices out of this run.
Pipelines created through GitLab's Pipelines API are also accepted, but only
when the API request includes `TEST_NT4=True`.

### Schedule post-training scripts

Create a pipeline schedule on the `nt4-posttraining` branch and add the
`TEST_NT4=True` variable. Schedules on other refs, and schedules without this
opt-in, do not create the post-training pipeline. Scheduled runs use
`RL_REF=nt4-posttraining` and forward their schedule source to `nemo-ci`.
Promotion is separately disabled by default; add `PROMOTE_RL_SQSH=True` to the
schedule variables to allow the tested squashfs to be promoted after the test
pipeline succeeds and the existing Nemo-CI cluster checks pass.

The GitLab pipeline variables are:

| Variable | Default | Purpose |
|---|---|---|
| `TEST_NT4` | `False` | Set to `True` to enable the manual UI, API, or scheduled Post-Training suite bridge |
| `PROMOTE_RL_SQSH` | `False` | Set to `True` on a schedule to allow promotion of the tested NT4 squashfs |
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
