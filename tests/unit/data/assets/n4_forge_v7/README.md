# N4 masking test assets

Offline CI fixture, **not training/inference assets**. The tokenizer keeps the
first 8,192 N4 vocabulary entries with their original IDs, the first 30 added
tokens, and every BPE merge whose operands/result are in that subset. Its byte
alphabet, pretokenizer and decoder are unchanged. This preserves the fixed
legacy newline/user/assistant IDs as well as whitespace/newline merges.

This exercises real Hugging Face BPE/offset handling without a model download;
it does not replace integration testing with the full vocabulary.

The template is an exact test-only copy of the published Forge !6136 bundle
from `/lustre/fsw/portfolios/nemotron/projects/nemotron_mfn_e2e/tokenizers/nemotron_4_v7`.
MR !6136 head: `e54e54627f1cc827b5c67c0068a462fddd4d0fed`.
Upstream template path:
`pyforge/pipelines/pipelines/posttraining/tokenizer/tokenizers/nemotron_4_v7/chat_template.jinja`.
SHA-256: `32beda77f1a7228fd585eba1662074e4531a39b6a9ee44675dac88bb5eda03e7`.
The fixture matches the bundle's added-token flags and namespaced visual
spellings at IDs 18/19/20; the remaining vocabulary IDs and BPE subset are kept.
Runtime templates still belong to the selected HF processor/checkpoint folder.

`test_energon_n4_native_tokenizer.py` uses these assets by default. Missing or
invalid assets fail rather than skip. Set `N4_TOKENIZER_PATH` to a full N4 HF
asset directory to run the same suite against production vocabulary and template.
The existing `L0_Unit_Tests_Megatron_{1,2,3,4}.sh` shards collect this `mcore` suite.
