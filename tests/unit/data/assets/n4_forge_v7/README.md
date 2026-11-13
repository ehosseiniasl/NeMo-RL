# N4 masking test assets

Offline CI fixture, **not training/inference assets**. The tokenizer keeps the
first 8,192 N4 vocabulary entries with their original IDs, the first 30 special
tokens, and every BPE merge whose operands/result are in that subset. Its byte
alphabet, pretokenizer and decoder are unchanged. This preserves the fixed
legacy newline/user/assistant IDs as well as whitespace/newline merges.

This exercises real Hugging Face BPE/offset handling without a model download;
it does not replace integration testing with the full vocabulary.

The template is an exact test-only copy of Forge !5223 revision
`17e280784800d9e51b3252200b0667c5db32ebea`,
`pyforge/pipelines/pipelines/posttraining/tokenizer/tokenizers/nemotron_4_v7/chat_template.jinja`.
SHA-256: `481e82b51d91d4209cca8f70b724c3b0883a04a17bb57776186f1aa93aa6d82b`.
Runtime templates still belong to the selected HF processor/checkpoint folder.

`test_energon_n4_native_tokenizer.py` uses these assets by default. Missing or
invalid assets fail rather than skip. Set `N4_TOKENIZER_PATH` to a full N4 HF
asset directory to run the same suite against production vocabulary and template.
The existing `L0_Unit_Tests_Megatron_{1,2,3,4}.sh` shards collect this `mcore` suite.
