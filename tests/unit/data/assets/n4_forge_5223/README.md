# Forge !5223 N4 chat template (test only)

Offline CI fixture, **not a training/inference asset**. This is the earlier
Forge N4 chat template, an exact copy of Forge !5223 revision
`17e280784800d9e51b3252200b0667c5db32ebea`,
`pyforge/pipelines/pipelines/posttraining/tokenizer/tokenizers/nemotron_4_v7/chat_template.jinja`.
SHA-256: `481e82b51d91d4209cca8f70b724c3b0883a04a17bb57776186f1aa93aa6d82b`.

Some checkpoints still ship this layout. It differs from the !6136 template in
`../n4_forge_v7` in whitespace only: no newline after the last turn, trailing
whitespace stripped from assistant text, and a newline before the tool calls
and after each call. The encoder accepts both layouts.

`test_n4_namespaced_media.py` uses it with the `n4_forge_v7` tokenizer to check
that `tools/audit_n4_chat_template.py` also accepts this layout.
