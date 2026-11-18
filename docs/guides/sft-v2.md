# SFT v2

## Optimizations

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
