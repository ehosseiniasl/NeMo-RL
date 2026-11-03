---
name: launch-gitlab-posttraining-tests
description: Launch NeMo-RL nightly post-training tests, MR unit/functional/smoke tests from a branch, or both groups under one parent pipeline through the GitLab Pipelines API. Use for requests to run post-training tests or branch MR tests, with optional image and test selection.
---

# Launch GitLab Branch Tests

Start the requested NeMo-RL test groups through the GitLab Pipelines API without
requiring an open MR.

## Select the mode

| Requested tests | `TEST_RL_MR` | `TEST_NT4` | Post-training suite |
|---|---|---|---|
| MR tests on a branch | `True` | `False` | Bridge fixes this to `nt4_mr_smoke` |
| Nightly/post-training only | `False` | `True` | `nt4_nightly`, or a user-selected suite |
| Both MR and nightly tests | `True` | `True` | `nt4_nightly`, or a user-selected suite for the nightly group |

For a plain post-training launch, retain the nightly/post-training-only default.
Select MR-only when requested, and both groups only when requested. MR coverage
consists of the configured changed-file unit shards, functional suites, and smoke
tests; it does not enable every unit test. Combined mode starts one dependent
`nemo-ci` pipeline at the selected RL commit. One RL-Gym image is built and
imported for unit shards, functional tests, MR smoke tests, and nightly tests.
All groups gate the parent. A supplied `TEST_IMAGE` or `TEST_SQSH_FILE` is shared
by every group.

## Inputs and defaults

- Pipeline ref: use the current local branch from `git branch --show-current`. Use a user-supplied branch when provided. If HEAD is detached and no branch was supplied, ask for a branch name.
- `NEMO_CI_REF`: defaults to `rl-nt4-ci`. When validating an unmerged `nemo-ci` companion, set this to its branch and report the override. Verify that the selected downstream ref contains the required MR supersession guard.
- `POSTTRAINING_REF`: always set to `nm4-ci` unless the user explicitly requests another Post-Training scripts branch or tag.
- `TEST_SQSH_FILE`: include only when the user supplies a sqsh filename or full path.
- `TEST_IMAGE`: include only when the user supplies a prebuilt Docker image.
- `TEST_REGEX_ON_THIS_COMMIT`: defaults to `NONE`, which selects every script in the configured suite. If the user supplies a test name, select its generated downstream job by setting this to `/.*<test-name>.*/`; escape regex metacharacters in the supplied name so it is treated literally. The match is against the generated job name, not the script path. Do not set this to the raw test name.
- Include both mode flags from the table so the requested mode is explicit.

For nightly-only or combined mode, set `POSTTRAINING_SCRIPT_SUITE=nt4_nightly`
unless the user requests another configured suite. For MR-only mode, omit this
variable: the bridge fixes the smoke suite independently of the form's nightly
default. In combined mode, this variable selects only the nightly group's suite.

`TEST_REGEX_ON_THIS_COMMIT` is shared by both groups in combined mode. Keep it at
`NONE` for full coverage. A requested filter must match jobs in both groups to
retain both; a filter matching only a nightly job can leave the MR smoke selector
with no matches. Use a single-group mode when the request is to run just one test.

## Launch

1. Read `.gitlab/README.md` and the relevant `.gitlab-ci.yml` rules if their behavior is not already known. Confirm the project remote, pipeline ref, downstream `NEMO_CI_REF`, and requested mode. The selected RL ref must contain the branch-trigger configuration. MR-only and combined launches require the selected `nemo-ci` ref to include the guard that skips MR supersession when `RL_MR_IID` is empty. Combined mode also requires support for `RL_INCLUDE_NIGHTLY=True`, multiple post-training suites, and the shared RL-Gym image. Do not substitute the current branch for a user-supplied branch.
2. Derive the GitLab API base URL and project path from the `origin` remote. For this repository the origin is on `gitlab-master.nvidia.com` and the project path is `dl/nemo/rl`. URL-encode the project path for `/api/v4/projects/:id/pipeline`.
3. Use an available GitLab API token from the environment (prefer `GITLAB_TOKEN`; otherwise use a configured GitLab CLI/API credential without displaying it). Never print or include the token in command output. If no usable token exists, explain that authentication is needed and provide the intended ref and variables without attempting an unauthenticated request.
4. POST to `/api/v4/projects/<encoded-project-path>/pipeline` with `ref=<pipeline-ref>` and variables:
   - `TEST_RL_MR` and `TEST_NT4` from the mode table
   - `POSTTRAINING_SCRIPT_SUITE=nt4_nightly` for nightly-only or combined mode, unless another configured suite was requested
   - `POSTTRAINING_REF=nm4-ci` (unless explicitly overridden)
   - `TEST_REGEX_ON_THIS_COMMIT=NONE` by default, or the generated-job-name regex for a supplied test name
   - `TEST_SQSH_FILE=<value>` only when supplied
   - `TEST_IMAGE=<value>` only when supplied
   - `NEMO_CI_REF=<companion-branch>` when validating an unmerged downstream companion

Prefer a JSON body with `variables` encoded as an array of key/value hashes. A
combined launch has this shape:

```json
{
  "ref": "your-branch",
  "variables": [
    {"key": "TEST_RL_MR", "value": "True"},
    {"key": "TEST_NT4", "value": "True"},
    {"key": "POSTTRAINING_SCRIPT_SUITE", "value": "nt4_nightly"},
    {"key": "POSTTRAINING_REF", "value": "nm4-ci"},
    {"key": "TEST_REGEX_ON_THIS_COMMIT", "value": "NONE"}
  ]
}
```

With curl form data, use repeated field names `variables[][key]` and
`variables[][value]` for each variable, for example for MR-only mode:

```bash
--form-string 'variables[][key]=TEST_RL_MR' \
--form-string 'variables[][value]=True' \
--form-string 'variables[][key]=TEST_NT4' \
--form-string 'variables[][value]=False' \
--form-string 'variables[][key]=POSTTRAINING_REF' \
--form-string 'variables[][value]=nm4-ci'
```

Do not use indexed fields such as `variables[0][key]`; GitLab rejected that encoding with `variables is invalid` in a real launch. Avoid shell interpolation of user input; pass values as safely quoted form data or use a small HTTP client with proper form encoding. If GitLab returns an error or the response is ambiguous, check whether a pipeline was created before retrying.

## Confirm the result

Read the API response and report whether GitLab created the pipeline, including
its ID, URL, ref, requested mode, and requested variables. Read back the pipeline
variables and downstream job selection when available to confirm the effective
mode. Read back `TEST_CLUSTER_REGEX` and `RL_CLUSTER_TAG` in both the root
`nemo-ci` pipeline and its RL child: both must equal the requested cluster regex,
with no empty value or unresolved variable reference. The branch bridge must
reference their dotenv aliases directly; an extra variable hop can lose the
cluster filter during trigger expansion and exclude every test job.
For combined mode, confirm there is one root `nemo-ci` bridge, using
`RL_INCLUDE_NIGHTLY=True` and `USE_GYM_CONTAINER=True`; nested generated test
pipelines are expected. Once created, the RL child must include the unit/functional
generator and bridge, the post-training generator and bridge, and the Gym image
import unless an existing squashfs was supplied. Distinguish creation from
queued/running jobs and passed tests. If the
request fails, report the HTTP/API error without exposing credentials. Do not
cancel or alter the pipeline as part of launch.

Refer to [`.gitlab/README.md`](../../.gitlab/README.md) for suite selection,
regex matching, and sqsh behavior.
