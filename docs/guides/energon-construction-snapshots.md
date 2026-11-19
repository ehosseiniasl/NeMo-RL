# Energon construction snapshots

SFTv2 can reuse recipe metadata, file existence checks, file sizes, and JSONL
index sizes across training loader owners. Each owner constructs its own loader
with its rank-specific sharding and checkpoint state. The replay scope ends
before the dataloader workers start. Sample reads, media decoding, and validation
loaders follow their normal paths.

Replay requires a compatible Energon build with the
[construction snapshot API](https://github.com/NVIDIA/Megatron-Energon/pull/342).
Use the Energon build in the NeMo-RL lockfile for this branch.

## Select a snapshot mode

| Key under `data.energon.construction_snapshot` | Values and behavior |
| --- | --- |
| Entire block | `null` (default) preserves ordinary parallel loader construction. |
| `mode` | Defaults to `auto` when the block is present and `mode` is omitted. `auto` captures on the first loader owner and replays on the remaining owners. `provided` verifies an offline snapshot on one owner before replaying it on every owner. Use `off` in a CLI override to restore ordinary parallel construction for a recipe that enables snapshots. |
| `path` | Required in `provided` mode. The controller must be able to read this path. It reads the file once. |
| `sha256` | Required in `provided` mode. Set this to the expected SHA-256 digest from the offline audit. |
| `recipe_identity` | Optional immutable recipe label. When omitted, SFTv2 derives an identity from the train source and Energon configuration. |
| `timeout_seconds` | Positive limit for each distributed setup phase. Defaults to 600 seconds. |

To capture in the job, replace the entire configuration block using the
following argument to the SFTv2 launcher:

```bash
'data.energon.construction_snapshot={mode:auto}'
```

The first loader owner records construction queries and the controller
distributes the resulting package through Ray. Replay logs metadata hits and
misses. Unrecorded queries use the filesystem as usual.

## Prepare a snapshot offline

Use `capture_metadata` around the loader constructor. The example assumes
`master_config` is the resolved, validated SFTv2 recipe and shows a single
logical rank with a non-MIMO loader. It builds the processor from the same
`policy.tokenizer` configuration as the training worker.

```python
from pathlib import Path

from nemo_rl.algorithms.utils import get_tokenizer
from nemo_rl.data.energon.sft_dataloader import build_energon_sft_loader
from nemo_rl.data.energon.startup_optimizations.capture_metadata import (
    capture_metadata,
)
from nemo_rl.data.energon.startup_optimizations.metadata_snapshot import (
    construction_recipe_identity,
)

data_config = master_config.data
policy = master_config.policy
processor = get_tokenizer(policy["tokenizer"], get_processor=True)
output = Path("construction-snapshot.json")
identity = construction_recipe_identity(data_config)
with capture_metadata(output, recipe_identity=identity):
    build_energon_sft_loader(
        data_config=data_config,
        source=data_config["train"],
        processor=processor,
        batch_size=policy["train_global_batch_size"],
        max_sequence_length=data_config["max_input_seq_length"],
        sequence_length_pad_multiple=policy["make_sequence_length_divisible_by"],
        split_role="train",
        logical_rank=0,
        logical_world_size=1,
        placement_fingerprint="offline-capture",
        only_unmask_final=master_config.sft.only_unmask_final,
    )
```

For a distributed capture, use the chosen owner's logical rank and world size,
divide the global batch size by that world size, and match any MIMO arguments.
See [`_configure_sft_dataloader`](../../nemo_rl/data/energon/sft_worker.py) for
the worker's constructor call. The example's placement fingerprint is a
placeholder for capture without checkpoint state.

Set `mode: provided`, `path` to the output file, and `sha256` to
`snapshot_sha256` in the adjacent `construction-snapshot.json.audit.json`.
Create the output directory before starting capture.
If capture used an explicit recipe label, set the same `recipe_identity` in the
training configuration.

Both capture modes use the same versioned format. In `auto` mode, a metadata
file that would exceed the 64 MiB contents budget is logged and read from storage.
Offline capture reports an error when it exceeds that budget. Packages are
limited to 128 MiB. Keep recipe inputs and dataset metadata stable during startup.
Regenerate an offline snapshot after changing the recipe, dataset metadata, or a
DSS version.

In `provided` mode, one loader owner compares captured YAML and JSON contents
with storage and checks the live JSONL file sizes against the recorded index
offsets. Training stops if either check finds a mismatch. The worker logs the
duration as `Construction snapshot verification: seconds=...`. Keep the dataset
immutable. These checks can miss same-size JSONL edits, changes to index files
alone, and changes to WebDataset shards.
