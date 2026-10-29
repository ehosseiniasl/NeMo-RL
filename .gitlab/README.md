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
`TEST_NT4=True` remains an exclusive post-training mode for manual/nightly runs.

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
