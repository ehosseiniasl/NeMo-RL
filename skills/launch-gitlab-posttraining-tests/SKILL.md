---
name: launch-gitlab-posttraining-tests
description: Launch the NeMo-RL post-training script suite through the GitLab Pipelines API, selecting a branch and optionally a sqsh image or individual test job.
when_to_use: Running post-training script tests from GitLab; launching the posttraining suite; 'launch post-training tests', 'run posttraining tests'.
---

# Launch Post-Training Tests

Start the NeMo-RL post-training script suite through the GitLab Pipelines API.

## Inputs and defaults

- Pipeline ref: use the current local branch from `git branch --show-current`. Use a user-supplied branch when provided. If HEAD is detached and no branch was supplied, ask for a branch name.
- `POSTTRAINING_REF`: always set to `nm4-ci` unless the user explicitly requests another Post-Training scripts branch or tag.
- `TEST_SQSH_FILE`: include only when the user supplies a sqsh filename or full path.
- `TEST_REGEX_ON_THIS_COMMIT`: defaults to `NONE`, which selects every script in the configured suite. If the user supplies a test name, select its generated downstream job by setting this to `/.*<test-name>.*/`; escape regex metacharacters in the supplied name so it is treated literally. The match is against the generated job name, not the script path. Do not set this to the raw test name.
- Always include `TEST_NT4=True`; API-created pipelines require this exact opt-in.

The suite itself defaults to `nt4_nightly` in `.gitlab-ci.yml`; leave `POSTTRAINING_SCRIPT_SUITE` unset unless the user requests a different configured suite.

## Launch

1. Read `.gitlab/README.md` and the relevant `.gitlab-ci.yml` rules if their behavior is not already known. Confirm the project remote and pipeline ref. Do not substitute the current branch for a user-supplied branch.
2. Derive the GitLab API base URL and project path from the `origin` remote. For this repository the origin is on `gitlab-master.nvidia.com` and the project path is `dl/nemo/rl`. URL-encode the project path for `/api/v4/projects/:id/pipeline`.
3. Use an available GitLab API token from the environment (prefer `GITLAB_TOKEN`; otherwise use a configured GitLab CLI/API credential without displaying it). Never print or include the token in command output. If no usable token exists, explain that authentication is needed and provide the intended ref and variables without attempting an unauthenticated request.
4. POST to `/api/v4/projects/<encoded-project-path>/pipeline` with `ref=<pipeline-ref>` and variables:
   - `TEST_NT4=True`
   - `POSTTRAINING_REF=nm4-ci` (unless explicitly overridden)
   - `TEST_REGEX_ON_THIS_COMMIT=NONE` by default, or the generated-job-name regex for a supplied test name
   - `TEST_SQSH_FILE=<value>` only when supplied

Encode `variables` as an array of key/value hashes. With curl form data, use the repeated field names `variables[][key]` and `variables[][value]` for each variable, for example:

```bash
--form-string 'variables[][key]=TEST_NT4' \
--form-string 'variables[][value]=True' \
--form-string 'variables[][key]=POSTTRAINING_REF' \
--form-string 'variables[][value]=nm4-ci'
```

Do not use indexed fields such as `variables[0][key]`; GitLab rejected that encoding with `variables is invalid` in a real launch. Avoid shell interpolation of user input; pass values as safely quoted form data or use a small HTTP client with proper form encoding. If GitLab returns an error or the response is ambiguous, check whether a pipeline was created before retrying.

## Confirm the result

Read the API response and report whether GitLab created the pipeline, including its ID, URL, ref, and effective requested variables. A successful API response means the pipeline was created; it does not mean its downstream test jobs passed. If the request fails, report the HTTP/API error without exposing credentials. Do not cancel or alter the pipeline as part of launch.

Refer to [`.gitlab/README.md`](../../../.gitlab/README.md) for suite selection, regex matching, and sqsh behavior.
