# nemotron_4_v7 chat template, current Forge main (test asset)

Offline CI fixture, **not a training/inference asset**. `chat_template.jinja`
is an exact copy of the current Forge nemotron_4_v7 chat template:
`pyforge/pipelines/pipelines/posttraining/tokenizer/tokenizers/nemotron_4_v7/chat_template.jinja`
at Forge main `70ca8006e00ca248e2ac2450ff6e4560e56b2adb`, which includes
`efefa12005` ("render V7 media parts inline, without newline or labels").
SHA-256: `7fe6dce0c9e83e68d5269f554992112f1e13b6b6c3b5f5bbd7a89c9dc73331cf`.

It renders image and video parts inline: no newline between text and a
following media part, no `<image N>` labels for 2 or more images, and
`<nemo:img>` / `<nemo:video>` for the parts. NeMo-RL passes media to the
template as text placeholders, so the template's media spellings do not
affect SFT rows.
The template in `../n4_forge_v7` is an older V7 copy (see its README) and is
not used by the test below.

`test_energon_patch_conversation.py` checks the `patch_conversation`
subflavor against this template, with the reduced tokenizer of
`../n4_forge_v7`.
