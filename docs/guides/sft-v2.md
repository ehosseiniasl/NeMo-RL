# SFT v2

## Optimizations

### Preprocess only the frames each encoder rank owns

With the Energon backend and `data.energon.task_encoder.name: nemotron4_multimodal`,
MIMO encoder ranks in SFT v2 (`examples/run_sft_v2.py`) preprocess only the frames
they own. This applies automatically to both HF and dynamic geometry. Each rank
still decodes the full planned frame schedule. Standard uint8 RGB video frames
also skip the PIL conversion with `visual_geometry: hf`.

| Configuration key | Values and default | Effect |
| --- | --- | --- |
| `data.energon.task_encoder.options.media_preprocessing_num_threads` | Positive integer, or `null` (default) to preserve the worker setting | Sets Torch CPU threads once per loader worker on MIMO encoder ranks. Has no effect with `data.energon.num_workers: 0` or on other ranks. |

Choose the thread count to fit the CPUs allocated per worker. For example,
`data.energon.task_encoder.options.media_preprocessing_num_threads: 4` selects
four threads per worker.

### Faster tokenization of preformatted Nemotron 4 text

Applies to SFT v2 (`examples/run_sft_v2.py`) with the Energon backend. The raw
tokenization fast path is automatic when all of the following hold:

- `data.backend: energon` and `data.energon.task_encoder.name: nemotron4_multimodal`.
- The source sets the subflavor `skip_chat_template: true` for preformatted text.
- The tokenizer is a Hugging Face fast tokenizer with a lossless ByteLevel setup
  and `split_special_tokens: false`.

There is no additional configuration switch. Each conversation is encoded once,
and turn ends are found from token byte lengths. When a turn ends inside a token,
the decode round trip changes the text, or the tokenizer does not qualify, the
loader uses the standard path to preserve token IDs and the loss mask. Template
rendering, sampling, RNG, and loader checkpoint formats are unchanged.

Build the task encoder after configuring the tokenizer. Rebuild it after changing
the vocabulary (for example, with `add_tokens`) or normalization settings. Each
encoder owns its fast path and serializes it together with its tokenizer for
spawned workers.

### Gigatoken for raw conversations

Select Gigatoken for the raw-conversation path described above:

| Key under `data.energon.task_encoder.options` | Values and default |
|---|---|
| `tokenizer_backend` | `installed` (default) or `gigatoken`. |

```yaml
data:
  backend: energon
  energon:
    task_encoder:
      name: nemotron4_multimodal
      options:
        tokenizer_backend: gigatoken
```

Gigatoken 0.11.0 is pinned in the base runtime dependencies and `uv.lock`.
Normal environment setup (`uv sync --locked`) installs it for the driver and
workers. The adapter owns the native engine and rebuilds it from its tokenizer
configuration in spawned workers. Shared HF tokenizer methods, template-rendered
conversations and unsupported sample boundaries retain the installed tokenizer.

An explicit Gigatoken selection requires a fast HF tokenizer with a lossless
ByteLevel BPE configuration and a matching byte vocabulary. Unsupported settings
fail during setup; unsupported per-sample boundaries use the reference path.
Checkpoint restoration permits enabling or disabling Gigatoken. Keep the tokenizer
assets unchanged; processor, dataset, packing and topology checks still apply.
Run `tests/unit/data/test_gigatoken_tokenizer.py` for native-engine, shared-tokenizer
isolation and spawned-worker coverage.

## Nemotron 4

### Patch older vision rows to the V7 render (`patch_conversation`)

Applies to SFT v2 (`examples/run_sft_v2.py`) with `data.backend: energon`, the
`nemotron4_multimodal` task encoder and `prompt_format: processor_chat_template`.

Many older Nemotron 4 vision sources use a deprecated format: their Qwen-style
markup is stored as plain text (`<think>` blocks and `<tool_call>` XML in
assistant turns, `<tool_response>` blocks in user turns, the tools XML in the
system prompt). Rendered as is, these rows differ from what the nemotron_4_v7
template writes for the same conversation. The `patch_conversation` subflavor
rewrites them so that they render like the equivalent structured row
(`reasoning_content`, `tool_calls`, role `tool`, `tools`).

The patch is off unless a source turns it on. It is a migration step for the
deprecated vision format only: new data uses the structured fields and does not
need it. To turn it on, set the boolean subflavor on each source in that format:

```yaml
- path: /path/to/vision_source.yaml
  subflavors:
    patch_conversation: true
```

- Set it only on vision sources in the inline format, not on text sources.
  Rows that already have `tools`, `reasoning_content`, `tool_calls` or role
  `tool` are left unchanged. `kimi_agent_traj_v1` (a GUI trajectory that lists
  its functions in prose) does not get it, by decision.
- The cookers `nemotron4_general_conversations_jsonl` and
  `nemotron4_general_conversations_webdataset` also read the flag: they keep the
  whitespace around media tags as written. They do this under any task encoder,
  so set the flag only on sources trained with `nemotron4_multimodal`.
- Any value other than `true`, `false` or no value stops the loader. With
  another prompt format or `skip_chat_template: true`, an explicit `true` also
  stops the loader. Other task encoders do not patch rows.
- A row whose assistant turn cannot be rewritten without ambiguity is dropped as
  `patch:<code>` (`think_unbalanced`, `think_multi`, `think_not_leading`,
  `tool_call_unbalanced` or `text_after_tool_call`). A system turn whose
  `<tools>` block has an unknown layout is kept as it is and trained. Both are
  recorded under `NRL_NM4_SAMPLE_DROP_DIR` when that is set, and the first
  unpatched system turn of each process is logged.
- Turning the flag on or off changes the trained tokens of those sources, and
  the loader checkpoint identity does not detect this. Keep the same setting
  when you resume a run.

The exact rewrite rules are in the module docstring of
[`nemotron4_patch_conversation.py`](../../nemo_rl/data/energon/multimodal/task_encoders/nemotron4_patch_conversation.py).
