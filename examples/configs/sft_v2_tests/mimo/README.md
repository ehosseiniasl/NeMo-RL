# NM4 MIMO

| Config | Node blocks | Encoder + language GPUs | CP / DP / EP | GBS / MBS / GA | Tokens | Steps |
|---|---|---:|---|---|---:|---:|
| [Smoke](vlm_sft-mimo-nm4-5n4g-2k-smoke.yaml) | `1,4` | 4 + 16 | 4 / 4 / 16 | 16 / 1 / 4 | 2,048 | 20 |
| [19 nodes](vlm_sft-mimo-nm4-19n4g-512k.yaml) | `3,16` | 12 + 64 | 64 / 1 / 32 | 4 / 1 / 4 | 524,288 | 500 |
| [19 nodes, GTP2](vlm_sft-mimo-nm4-19n4g-512k-gtp2.yaml) | `3,8,8` | 12 + 64 | 32 / 1 / 32 (GTP2) | 4 / 1 / 2 | 524,288 | 500 (inherited) |
| [36 nodes](vlm_sft-mimo-nm4-36n4g-512k.yaml) | `4,8,8,8,8` | 16 + 128 | 64 / 2 / 32 | 8 / 1 / 4 | 524,288 | 500 |
| [512 language GPUs](vlm_sft-mimo-nm4-144n4g-512llm-512k.yaml) | `16` + `8` x 16 | 64 + 512 | 64 / 8 / 32 | 32 / 1 / 4 | 524,288 | 12000 |
| [Video T=2 smoke](vlm_sft-mimo-nm4-19n4g-512k-video-tc-smoke.yaml) | `3,16` | 12 + 64 | 64 / 1 / 32 | 4 / 1 / 4 | 524,288 | 30 |

## HF EP32 recipes

The 19-node recipe starts from the SSA stage-2 top-k 2048 HF export: both
pretrained-checkpoint fields are `null`, and the tokenizer follows
`policy.model_name`. It sets MTP3, EP32, 32 HybridEP ranks per NVLink domain, MNNVL,
and unpadded dispatch. The 36-node and 144-node recipes inherit those settings
and set their own topologies, batch sizes, and checkpoint intervals. The smoke
recipe also inherits the HF initialization, but uses EP16 and padded dispatch
because its EP groups span different CP replicas.

The HybridEP domain size counts participating ranks within an expert group;
it does not require the Slurm component to have the same number of GPUs.
The 19-node `3,16` allocation places all 64 language GPUs in one segment,
which can contain both EP32 groups. Separate 8-node language components are
an alternative placement, not a requirement for EP32.

## Launch

The launcher uses the YAML's HF initialization by default. An unset, empty, or
`null` `MIMO_PRETRAINED_CHECKPOINT` leaves the YAML's checkpoint settings unchanged.

Run on a Slurm login node (`launch.sh` calls `sbatch`), from the root of a clone with submodules
(`git submodule update --init --recursive`):

```bash
export CONTAINER=/lustre/fsw/portfolios/nemotron/projects/nemotron_sw_ci/nemo_rl_ci/sqsh_files/high_stripe/rl-nt4.73975125.sqsh
export MOUNTS="/lustre/fsw:/lustre/fsw,/scratch/fsw:/scratch/fsw,$PWD:/opt/nemo-rl"
export GPUS_PER_NODE=4 SBATCH_ACCOUNT=<account> SBATCH_PARTITION=batch SBATCH_TIMELIMIT=02:00:00
CONFIGS=examples/configs/sft_v2_tests/mimo
bash "$CONFIGS/launch.sh" "$CONFIGS/vlm_sft-mimo-nm4-5n4g-2k-smoke.yaml" 1,4
bash "$CONFIGS/launch.sh" "$CONFIGS/vlm_sft-mimo-nm4-19n4g-512k.yaml" 3,16
bash "$CONFIGS/launch.sh" "$CONFIGS/vlm_sft-mimo-nm4-36n4g-512k.yaml" 4,8,8,8,8
bash "$CONFIGS/launch.sh" "$CONFIGS/vlm_sft-mimo-nm4-144n4g-512llm-512k.yaml" 16,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8
```

Extra arguments are Hydra overrides, for example `sft.max_num_steps=100 logger.wandb_enabled=false`.

## Starting checkpoint

The shared checkpoint views on AGA are under
`/scratch/fsw/portfolios/nemotron/projects/nemotron_n4_pre/users/ykarnati/nm4_sft`:

| Version | Directory under the shared root | Starting weights |
|---|---|---|
| Pretraining | `pretraining/iter_0568125` | Original pretraining weights, including the original embedding and output rows. |
| Embedding reinitialized | `embedding_reinitialized/iter_0568125` | Production starting weights: 2,026 rows in both the input embedding and output layer were reinitialized. |

Both are MIMO-compatible metadata views of iteration 568125, with direct symlinks to the original
tensor files. The original files must remain available. These views contain model weights for SFT
initialization, not optimizer/RNG state for resuming a training run. Access requires the existing
Nemotron project permissions; `PROVENANCE.json` in each view records its sources and metadata hashes.

The 19-node, 36-node, and 144-node YAMLs start directly from the HF export.
To explicitly initialize from a native Bridge checkpoint, set
`MIMO_PRETRAINED_CHECKPOINT` to its directory. `launch.sh` then supplies the full
`checkpointing.pretrained_checkpoint` mapping, including `format: megatron_bridge`,
so the override also works when the YAML's checkpoint block is `null`.
An existing saved run under
`checkpointing.checkpoint_dir` takes precedence for automatic resume; use a fresh
output directory when comparing starting weights.

## Starting directly from HF

Set both `policy.pretrained_checkpoint` and `checkpointing.pretrained_checkpoint`
to `null` and point `policy.model_name` at the full HF MIMO checkpoint (a local
directory or Hub ID). Bridge initializes weights after building the encoder and
language process groups, before optimizer master weights are created. An existing
run checkpoint takes precedence on resume. Use a fresh checkpoint directory for a
fresh HF initialization. This requires the Bridge support merged in
[Bridge !41](https://gitlab-master.nvidia.com/dl/nemo/Megatron-Bridge/-/merge_requests/41);
this MR pins that support from Bridge `nt4-posttraining` at `ceb9b4d44a`.

The [18-node sparse-HF recipe](vlm_sft-mimo-nm4-18n4g-512k-hf.yaml) records the
18-node validation geometry and settings (8 encoder + 64 language GPUs, CP64/EP64,
MXFP8, GBS4, 512K capacity, packing buffer 500). Its sparse processor and real-token
handling additionally require NeMo-RL !425 and !426, and the worker environment
needs `simplified_sparse_attention>=0.1.0.dev6`. Model/data paths require AGA project
access; adjust them and install runtime dependencies in the container before use.
The recipe does not embed the original experiment's private Python overlay path.
It sets `visual_geometry: dynamic` with the `nemotron4_processor` patch budget, so
images and video frames keep the dynamic-resolution geometry instead of the HF
processor's 1036-px `longest_edge` resize. Dynamic geometry is also the default for
`processor_chat_template`; set `visual_geometry: hf` to resize with the processor.
On `processor_chat_template`, both geometries produce the pixels of the NM4 export
processor used at eval: transparency composited onto white, then `cv2.INTER_AREA`.
The legacy prompt formats keep their PIL resize. This needs `opencv-python-headless`
(`cv2`) in the worker environment; the container does not ship it, so add it (for
example on `PYTHONPATH`). The task encoder fails at startup without it.

Resuming a run saved before dynamic became the default: a `processor_chat_template`
run that used the old HF default now fails its loader-identity check on resume. Set
`visual_geometry: hf` to resume it unchanged. A fresh fine-tune from an HF-geometry
checkpoint gets dynamic geometry unless it sets `hf`.

`dynamic_image_budget` applies only to this SFT loader. RL rollouts and vLLM serving
take image geometry from the processor (`size.longest_edge` of the exported processor),
so a model trained with the 12,100-patch budget sees about half the image tokens per
axis through a processor with `longest_edge` 1036. Export a processor whose geometry
matches the SFT budget for those paths.

The YAML already sets both pretrained-checkpoint fields to null. The launcher
preserves those settings by default:

```bash
CONFIGS=examples/configs/sft_v2_tests/mimo
bash "$CONFIGS/launch.sh" "$CONFIGS/vlm_sft-mimo-nm4-18n4g-512k-hf.yaml" 2,16 \
  checkpointing.checkpoint_dir=/data/nemorl-runs/hf-validation \
  sft.max_num_steps=10
```

For a direct invocation inside a running allocation, the YAML already clears both
settings:

```bash
uv run --no-sync examples/run_sft_v2.py \
  --config examples/configs/sft_v2_tests/mimo/vlm_sft-mimo-nm4-18n4g-512k-hf.yaml \
  checkpointing.checkpoint_dir=/data/nemorl-runs/hf-validation sft.max_num_steps=10
```

After verifying `/data/nemorl-runs/hf-validation/step_10/training_info.json`, repeat
with the same checkpoint directory and `sft.max_num_steps=200` to resume. The
historical validation required that exact checkpoint using
`NEMO_RL_REQUIRE_RESUME=1` and
`NEMO_RL_EXPECTED_RESUME_CHECKPOINT=/data/nemorl-runs/hf-validation/step_10`.
The resumed invocation also used
`+policy.megatron_cfg.scheduler.use_checkpoint_opt_param_scheduler=true`.
The 10-step save and resume-to-200 GPU run validated the combined !424/!425/!426
patches; it is not an isolated validation of !424 or of subsequent review edits.

## Video temporal compression smoke

[`vlm_sft-mimo-nm4-19n4g-512k-video-tc-smoke.yaml`](vlm_sft-mimo-nm4-19n4g-512k-video-tc-smoke.yaml) is the 19-node
recipe with video temporal compression: the vision encoder embeds each tubelet of T=2 video frames as one set of
tokens. `policy.megatron_cfg.mimo.video_temporal_compression` builds the T=2 encoder, and its `temporal_patch_size` follows
`data.energon.task_encoder.options.temporal_patch_size`. Like the parent, it starts directly from the SSA stage-2 HF
export. That export declares T=1 and has no video patch embedder; with `init_missing_video_embedder`, the HF import
derives it from the image patch embedder. It runs 30 steps, saves every 10 steps to its own
`checkpointing.checkpoint_dir`. Only this block turns T>1 on for a T=1 source checkpoint; no other key changes T:

```bash
bash "$CONFIGS/launch.sh" "$CONFIGS/vlm_sft-mimo-nm4-19n4g-512k-video-tc-smoke.yaml" 3,16
```

To start from a T=1 Megatron checkpoint instead, set `MIMO_PRETRAINED_CHECKPOINT=<checkpoint>` (or add
`'checkpointing.pretrained_checkpoint={path:<checkpoint>,format:megatron_bridge}'`). The load then derives the video
patch embedder, and the run starts with finetune semantics (step, LR schedule, optimizer and data state start fresh).
To check resume, relaunch with the same checkpoint dir and a larger `sft.max_num_steps`. A resume cannot change T.

Behaviour change for T=1 configs: with `data.energon.task_encoder.name: nemotron4_multimodal`, SFT v2 now checks that
`options.temporal_patch_size` equals the model's T. The option defaults to 2, so a T=1 model that leaves it unset
now fails at setup with a message that says what to set. Before this check such a config was silently mismatched.
The in-repo NM4 configs already set `temporal_patch_size: 1` (`nm4_generalist_*.yaml`, `guyue*.yaml`).

## Notes

- `CONTAINER` defaults to `high_stripe/rl-nt4.73975125.sqsh`, the 128-stripe copy of CI build 73975125
  (`rl-gym.73975125.sqsh`, 8 stripes; same image). Use the 128-stripe copy for multi-node runs: on 450 nodes the
  8-stripe copy took about 28 minutes to start, and the idle-GPU reaper cancelled the jobs before update 1.
- The container is a frozen environment: `launch.sh` runs `uv run --no-sync`. NeMo RL prints a
  "Container/Code Version Mismatch" warning; this is expected.
- `MOUNTS` maps the repository to `/opt/nemo-rl` (Ray workers import NeMo RL, Bridge and Core from there) and adds
  `/lustre/fsw` and `/scratch/fsw` (checkpoint, model, tokenizer and data paths in the recipes).
- W&B is on (base recipe). Without W&B credentials, add `logger.wandb_enabled=false`.
- The 19-node, 36-node and 144-node recipes save to `/data/nemorl-runs/...` every 200, 10 and 500 steps, respectively. Mount that path, or add
  `checkpointing.checkpoint_dir=<path>` or `checkpointing.enabled=false`. The 5-node smoke does not save; the video
  smoke saves every 10 steps.
- Logs: `<repository>/<job id>-logs/`. TensorBoard: `logs/<recipe name>/exp_*/tensorboard/`.
- The shared views retain per-expert chunks from pretraining, avoiding the old `rf2` view's full-tensor
  reads for each expert. Their source views passed 5-node loading/training smoke tests (jobs 1274195
  for pretraining and 1274045 for embedding reinitialized). The published paths were verified by
  metadata hashes and tensor-link targets; GPU tests were not repeated after publication.
  See the [checkpoint study](http://10.57.213.224:8765/reports/nm4-vlm/post_training/pretrain_ckpt_load.md).
  Loading at 144 nodes has not been measured with these views.
- Historical reference (AGA, rl-gym.73975125): smoke 20/20, about 9.2 s per update; the previous 18-node layout with `sft.max_num_steps=100`:
  10.12 s per update (mean of updates 11-100).

## GTP2 production recipe

[The GTP2 recipe](vlm_sft-mimo-nm4-19n4g-512k-gtp2.yaml) inherits the HF checkpoint,
model, processor, dataset, MTP3, training schedule, and checkpoint settings from
the base 19-node recipe. It overrides CP32/GTP2 and the corresponding per-rank
token capacity, plus output names to keep runs separate. The inherited storage
unit count remains `${mul:2, ${cluster.num_nodes}}`.
It uses 12 encoder GPUs and 64 language GPUs (CP32, GTP2, DP1, EP32, EGTP1),
with two independent language data lanes and two accumulation steps for GBS4.

The [historical 200-step production run](https://wandb.ai/nvidia/rohit-nt4-posttraining/runs/ysbtk6av)
used the embedding-reinitialized Megatron checkpoint and MTP2 with checkpoint
saving disabled. It is a reference for the earlier setup, not GPU validation of
this inherited HF/MTP3 recipe.

The runtime needs Bridge [!50](https://gitlab-master.nvidia.com/dl/nemo/Megatron-Bridge/-/merge_requests/50),
[!51](https://gitlab-master.nvidia.com/dl/nemo/Megatron-Bridge/-/merge_requests/51), and
[!52](https://gitlab-master.nvidia.com/dl/nemo/Megatron-Bridge/-/merge_requests/52),
in addition to the NeMo-RL GTP data-lane changes. Validation used
`rl-nt4.78526129.sqsh`; keep the checkout and its submodules on the worker Python path.
The recipe inherits `NVTE_USE_CUTLASS_GROUPED_GEMM=0`. In the inspected TE build
`2.20.0.dev0+gd73cb8050d4a` from `rl-nt4.78526129.sqsh`, this flag's CUTLASS
backend requires SM90 (Hopper), so setting it to `1` has no effect on GB300:
both values select the cuBLAS fallback. This flag is separate from
`NVTE_CUTEDSL_FUSED_GROUPED_MLP`, which remains inherited from the base recipe.

Inside a running 19-node allocation with the repository mounted at `/opt/nemo-rl`:

```bash
export NM4_CI_RUN_TAG=gtp2-production-$(date -u +%Y%m%dT%H%M%SZ)
uv run --no-sync examples/run_sft_v2.py \
  --config examples/configs/sft_v2_tests/mimo/vlm_sft-mimo-nm4-19n4g-512k-gtp2.yaml
```

Logs and the W&B run name include `NM4_CI_RUN_TAG` (default: `gtp2`). Use a new
tag for each run. For a matched GTP1 comparison, keep everything else fixed and
set `policy.megatron_cfg.model_overrides.gtp_weight_remat_size=1`,
`policy.megatron_cfg.mimo.parallelism.module_parallelisms.language.gtp_weight_remat_size=1`,
and `policy.megatron_cfg.mimo.parallelism.module_parallelisms.language.data_parallel_size=2`.
