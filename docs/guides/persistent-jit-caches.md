# Persistent JIT Compile Caches

vLLM and the Megatron trainer compile kernels when they start (TorchInductor, Triton, FlashInfer, CUDA), which takes minutes on large models. This feature keeps the compiled files in a shared folder, so the next job with the same setup skips most of that work.

## Turn it on

Set two variables in the environment the Ray nodes start with:

| Variable | What it is | Example |
|---|---|---|
| `NRL_COMPILE_CACHE_SHARED_DIR` | Folder that keeps the caches between jobs. It must be visible inside the container on every node, e.g. add it to `MOUNTS`. | `/lustre/.../compile_cache` |
| `NRL_COMPILE_CACHE_LOCAL_DIR` | Fast storage on each node that the compilers use during the job. | `/tmp/nemo_rl_compile_cache` |

Each worker type has its own cache: `vllm` (the generation engines) and `megatron` (the trainer), in `<shared>/vllm` and `<shared>/megatron`. To keep one type somewhere else, set `NRL_COMPILE_CACHE_VLLM_DIR` or `NRL_COMPILE_CACHE_MEGATRON_DIR`.

Before a vLLM engine compiles, NeMo RL copies the `vllm` cache onto every node the engine runs on (once per node) and waits for it. The Megatron workers copy the `megatron` cache onto their nodes and wait for it in the same way when they start (unless `NRL_MCORE_PERSISTENT_CACHE=1`, see [Megatron-LM persistent cache](#megatron-lm-persistent-cache)). The compilers then use `<local>/<type>`; each vLLM engine uses its own folder, `<local>/vllm_engines/<n>`, filled from the node's copy.

Writing new files back is the launcher's job. With `ray.sub`, start it in `SETUP_COMMAND`, which runs on every node before `ray start`. Start the copies there too, so they overlap Ray start-up and the workers find them done. A node does not know its role at that point, so every node copies both types (unless `NRL_MCORE_PERSISTENT_CACHE=1`: nothing reads the `megatron` copy then, so leave `megatron` out of both commands, see [Megatron-LM persistent cache](#megatron-lm-persistent-cache)):

```bash
export SETUP_COMMAND='
SYNC=/opt/nemo-rl/nemo_rl/utils/cache_sync.sh   # the checkout in the NeMo RL image
rm -rf "$NRL_COMPILE_CACHE_LOCAL_DIR"   # node storage may outlive the job
(bash $SYNC seed-type vllm; bash $SYNC seed-type megatron) >>"$(dirname "$0")/cache_seed_$(hostname -s).log" 2>&1 &
pidfile=/tmp/nemo_rl_cache_sidecar_$(basename "$(dirname "$0")").pid   # once per node, even if ray start is retried
if ! kill -0 "$(cat "$pidfile" 2>/dev/null)" 2>/dev/null; then
  bash $SYNC sidecar-types 60 "$(dirname "$0")/ENDED" vllm megatron >>"$(dirname "$0")/cache_sync_$(hostname -s).log" 2>&1 &
  echo $! >"$pidfile"
fi'
```

Both lines that start a command must end in `&`: `ray.sub` runs `SETUP_COMMAND` in the foreground, so a command without it keeps `ray start` from running. The setup script is written to the job's log folder, so `$(dirname "$0")/ENDED` is the marker `ray.sub` writes when the job ends; the write-back makes one last pass then.

`NRL_COMPILE_CACHE_FORCE_FRESH=1` starts every node empty but still writes back.

## What it covers

Covered: vLLM generation engines (also those spanning several nodes), the Megatron trainer, and the external vLLM pools (`POOL_CACHE_DIR`, see `tools/external_gym_vllm/README.md`).

Not covered: the DTensor/Automodel trainer, SGLang, and kernels compiled in the last minute of a job (write-back only takes files that have not changed for `NRL_COMPILE_CACHE_MIN_AGE_MIN` minutes, default 1).

The cache only helps a job that compiles the same thing: same model, parallelism, `max_model_len`, batch and CUDA graph sizes, GPU type, container image and vLLM version. Anything else compiles as usual; the compilers key their files by these inputs, so a job never uses a wrong entry.

## How it behaves

- Files on the shared folder are never replaced or deleted, only added. A file appears there whole or not at all (written under a temporary name, then renamed).
- Nodes take turns writing back (a lock folder next to each type's cache). A node that finds it busy tries again at the next pass; the last pass waits up to 2 minutes, then logs how many files it could not publish.
- A failed copy or write-back (for example a filesystem error) only logs a warning: the job compiles what is missing. A missing script, `rsync` or `flock`, or only one of the two variables set, stops the job at start.
- The cache only grows. A job that compiles something again (a cold run, a node without the copy) adds a second copy under new file names, and old entries stay. Reset it when it gets large.

## Reset

Delete `<shared>/<type>` (or the whole shared folder) between jobs. The next job compiles everything and writes it back.

## Megatron-LM persistent cache

The Megatron-LM that Megatron-Bridge pins (the `NVIDIA-NeMo/nv-mistralai-megatron` fork) has its own kernel cache tool, `tools/persistent_cache`. Stock Megatron-LM does not have it. With `NRL_MCORE_PERSISTENT_CACHE=1`, every Megatron policy worker (the trainer) uses it in place of the cache above. Megatron value workers are not changed.

What changes for the trainer:

- Megatron-LM's shim takes over the Inductor, Triton and CUDA cache folders. It adds folders for HybridEP, cuDNN and the fused-kernel extensions. It also keeps Triton autotune results for kernels whose configs have a pre-hook, and Inductor's runtime autotune choices.
- The FlashInfer and flash-attention CuTe caches that `NRL_COMPILE_CACHE_*` gives the trainer are not kept.
- vLLM keeps `NRL_COMPILE_CACHE_*` either way.

### Variables

Export these in the driver's environment, before the training script calls `init_ray()`. NeMo RL passes that environment on to every worker.

| Variable | What it does |
|---|---|
| `NRL_MCORE_PERSISTENT_CACHE` | `1`, `true`, `yes` or `on` turns the cache on: every Megatron policy worker starts with Megatron-LM's `_triton_patch_shim` first on `PYTHONPATH`, and the shim sets up the cache on each node by itself. Unset, empty, `0`, `false`, `no` or `off` leaves it off. Any other value stops the job when the workers are created. |
| `MCORE_CACHE_DIR` | The cache folder. It must be visible inside the container on every node, like `NRL_COMPILE_CACHE_SHARED_DIR` (e.g. add it to `MOUNTS`). A seed run creates the folder if it is missing, so with a path that is not mounted the seed can run to the end and leave nothing on the shared filesystem. |
| `MCORE_CACHE_MODE` | `read` (the default) uses a cache, `write` seeds one. Any other value, or `write` without `MCORE_CACHE_DIR`, stops the job when the workers are created. |
| `MCORE_CACHE_DIR` not set | In `read` mode a cache baked into the image is used (a `MANIFEST` file in `/opt/mcore_cache`, or in `MCORE_CACHE_IMAGE_DIR`). If the image has none, nothing is cached and nothing is logged. `NRL_COMPILE_CACHE_*` is off for the trainer too, so the trainer then has no persistent cache at all. |
| `MCORE_INDUCTOR_AUTOTUNE_RESTART_CACHE` | Records Inductor's runtime autotune choices in a seed run and replays them in a reuse run. NeMo RL sets it to `1` in the workers. Export `0` on the driver to turn it off. |
| `TRITON_CACHE_AUTOTUNING` | Not set by NeMo RL. Megatron-LM's docs describe it as saving each Triton autotune winner, and Megatron-LM's `enable.sh` sets it to `1`. If you want it, export it in the launcher or set it in the recipe. In Mamba's deterministic mode (`MAMBA_DETERMINISTIC=1`) it also changes which kernel configs are tried: with `1` (and Triton 3.4.0 or newer) all candidates are timed, without it one config is pinned. |
| `MCORE_INDUCTOR_PREWARM_WEIGHTED_RELU` | MIMO (multimodal in/out) models only, for supervised fine-tuning (SFT) and GRPO (group relative policy optimization) alike. With `1`, each rank that owns the language model runs the fused weighted squared-ReLU functions before the model is allocated, at three row counts: two below the 2^31-element indexing limit and one that reaches it. The compiled graphs for both indexing ranges then exist before the first step. This warms the running process and is not a saved cache. It needs BF16 (bfloat16), a fused weighted squared-ReLU mixture-of-experts (MoE) layer, a positive tanh clamp, a valid expert width, and free GPU memory of about 64 GiB plus a tenth of the GPU's total. A rank that does not meet these, or does not own the language model, logs `[INDUCTOR PREWARM] rank=<n> skipped: <reason>` and carries on. It needs the shim loaded in the worker, which `NRL_MCORE_PERSISTENT_CACHE=1` does; if the shim is not loaded, the job stops at model setup. A cache baked into the image can turn it on by itself; export `0` to keep it off. |
| `NRL_MCORE_CACHE_SHIM_DIR` | Only to use a shim other than the one in the Megatron-LM checkout that provides `megatron.core`. |

Other variables the shim reads (see `README.md` in the tool's folder) reach the workers the same way when exported on the driver.

Set these variables on the driver, not in the recipe's `policy.megatron_cfg.env_vars`:

- `NRL_MCORE_PERSISTENT_CACHE` and `NRL_MCORE_CACHE_SHIM_DIR`: that block reaches only the worker process, after NeMo RL has built the worker's `PYTHONPATH` from the driver's environment. `NRL_MCORE_PERSISTENT_CACHE=1` set there stops the worker at start with an error, and so does a different shim folder.
- `MCORE_INDUCTOR_AUTOTUNE_RESTART_CACHE` and the two CuTe switches below: NeMo RL sets them for the workers from the driver's value or its own default, and that overwrites a recipe value.
- `MCORE_CACHE_DIR` and `MCORE_CACHE_MODE`: a recipe value reaches the worker and the shim uses it, but the checks in the table read only the driver's environment. A value set only in the recipe is not checked, and `MCORE_CACHE_MODE=write` on the driver with the folder only in the recipe stops the job.

### CuTe caches and `enable.sh`

The shim's two CuTe cache switches, `MCORE_CUTE_DSL_FILE_CACHE` and `MCORE_CUTE_DSL_AOT_CACHE`, are `0` in the workers by default. Nemotron 4 (NT4) needs them off: kernels loaded from the CuTe cache break the sparse-attention kernels' preload. A value exported on the driver wins, and NeMo RL logs a warning when a switch reaches the workers as `1`.

Do not source Megatron-LM's `tools/persistent_cache/enable.sh` on the driver. `NRL_MCORE_PERSISTENT_CACHE=1` replaces it. `enable.sh` sets both CuTe switches to `1` unless they are already set, and it puts the shim on `PYTHONPATH` for every Ray process, the vLLM workers included.

### torch.compile job id

Leave torch's `TORCH_COMPILE_JOB_ID` (alias `TORCH_COMPILE_STICKY_PGO_KEY`) unset for SFT with this cache. With a job id, torch.compile saves the shape profiles it learned in the `dynamo` folder under `TORCHINDUCTOR_CACHE_DIR`. The shim points `TORCHINDUCTOR_CACHE_DIR` into the seeded cache, so a seed taken with a job id carries those profiles, and a reuse run with the same job id loads them. An SFT run that loaded saved profiles hung at step 1.

### Make and use a cache

A cache is valid only for the image, code and recipe it was seeded on, parallelism included. Megatron-LM's scripts are in the NeMo RL checkout, in `3rdparty/Megatron-Bridge-workspace/Megatron-Bridge/3rdparty/Megatron-LM/tools/persistent_cache/`.

1. **Seed.** Run the recipe with `NRL_MCORE_PERSISTENT_CACHE=1`, `MCORE_CACHE_MODE=write` and `MCORE_CACHE_DIR=<new, empty folder on the shared filesystem>`. Make it a short run with a fixed number of steps (Megatron-LM's own seed runs 20 iterations), not a full training run: in `write` mode every rank compiles into the shared folder for the whole run. Export `MCORE_INDUCTOR_PREWARM_WEIGHTED_RELU=1` too if the reuse runs will use the prewarm. Without `NRL_MCORE_PERSISTENT_CACHE=1` the run works as usual and writes nothing. When the seed ends, `<MCORE_CACHE_DIR>/cache_write/_node/` must hold at least one `node-*` folder.
2. **Merge.** On a login node, from the NeMo RL checkout:

   ```bash
   MCORE_CACHE_DIR=<folder> bash 3rdparty/Megatron-Bridge-workspace/Megatron-Bridge/3rdparty/Megatron-LM/tools/persistent_cache/consolidate_cache.sh
   ```

   It writes one archive for each scope the seed filled, `<folder>/consolidated/<scope>.tar.zst`.
3. **Reuse.** Run with `NRL_MCORE_PERSISTENT_CACHE=1`, `MCORE_CACHE_MODE=read` and the same `MCORE_CACHE_DIR`. The first process on each node unpacks the archives into node-local storage, once per Slurm job. `bake_cache_image.sh` in the same folder can put the merged cache into the container image instead; see the `README.md` next to it.

### Check that a run reused the cache

- The first Megatron policy worker to start on each node logs a line that starts with `[CACHE NODE SETUP] extracted mode=read base=<node-local folder> in <seconds>s`, followed by one `<scope>=<result>` for each scope: `ok` or `ok-python-zstd` for a scope it unpacked, `missing` for a scope that has no archive, and `failed` for an archive it could not unpack (a `scope <scope> NOT restored` line gives the reason, and that scope is cold). With a cache baked into the image the line starts with `image cache in place` or `image cache copied` instead.
- `<scope>=missing` for every scope means the folder holds no merged cache: `MCORE_CACHE_DIR` is wrong, or the merge step was skipped. The run is cold, and nothing else reports it.
- The shim unpacks once per node-local folder and Slurm job id. A later run that finds the folder of an earlier run with the same job id logs no line and keeps that copy, even after `MCORE_CACHE_DIR` was corrected or the cache was merged again. That is a second run in the same Slurm allocation, and, without Slurm (no `SLURM_JOB_ID`), every later run that sees the same folder. To unpack again, start a new Slurm job or export `MCORE_CACHE_LOCAL=<new node-local folder>`.
- For Triton, export `TRITON_AUTOTUNE_PATCH_DEBUG=1`. The shim then logs `[TRITON_PATCH]` lines for the kernels whose configs have a pre-hook: `full_hit` when a saved autotune result was reused, `no_cache_file` or `partial_hit` when the kernel was timed again.
- `MCORE_CACHE_STATS=1` does nothing here: only `enable.sh` reads it.
- Compare the time of the first step, and the loss, with a run without the cache.

## Replacing the script

`NRL_COMPILE_CACHE_SYNC_SCRIPT` points NeMo RL at another script, for example one that copies from object storage. NeMo RL only calls `<script> seed-type <type>`, with the variables above in the environment. The script must:

1. copy the type's cache to `<local>/<type>` and return when the copy is done;
2. be safe to call from several processes on one node at once, copying only once;
3. exit 0 when there is nothing to copy, and when a copy fails but the job can go on;
4. exit non-zero only for errors in the setup; NeMo RL then stops.

Writing back stays with the launcher.
