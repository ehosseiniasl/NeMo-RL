import os

from transformers import AutoProcessor

from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_tokenization import (
    MM_MARKER,
    _processor_image_token_id,
    _processor_template_tokens_and_mask,
)

p = AutoProcessor.from_pretrained(
    os.environ["NM4_HF_CHECKPOINT"], trust_remote_code=True
)
image_id = _processor_image_token_id(p)
for image in (False, True):
    messages = [
        {
            "role": "user",
            "content": ("<img>" + MM_MARKER + "</img> " if image else "")
            + "Describe this.",
        },
        {"role": "assistant", "content": "A small house."},
    ]
    ids, mask, positions = _processor_template_tokens_and_mask(
        messages, p, train_only_on_last_assistant_turn=False, assistant_turn_loss=None
    )
    assert mask.sum() > 0
    assert len(positions) == int(image), (positions, ids)
    assert int((ids == image_id).sum()) == int(image)
    if image:
        assert ids[positions[0]] == image_id and mask[positions[0]] == 0
    print(
        "PASS",
        image,
        "tokens",
        len(ids),
        "trainable",
        int(mask.sum()),
        "image_id",
        image_id,
    )

from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_tokenization import (
    tokenize_nemotron_conversation,
)

options = dict(
    processor=p,
    prompt_format="processor_chat_template",
    skip_chat_template=False,
    train_only_on_last_assistant_turn=False,
    tool_response_as_turn_boundary=False,
    assistant_turn_loss=None,
)
for image in (False, True):
    for literal in (False, True):
        messages = [
            {
                "role": "user",
                "content": ("<img>" + MM_MARKER + "</img> " if image else "")
                + "Describe this.",
            },
            {
                "role": "assistant",
                "content": "A small house."
                + ((" " + p.image_token) * 7 if literal else ""),
            },
        ]
        try:
            result = tokenize_nemotron_conversation(messages, **options)
        except ValueError as error:
            assert literal and "reserved image token" in str(error), error
        else:
            assert not literal
            assert int((result[0]["token_ids"] == image_id).sum()) == int(image)
        print("PASS reserved-image guard", image, literal)
# The raw text-only path must reject the same collision before packing.
try:
    tokenize_nemotron_conversation(
        [{"role": "assistant", "content": "HTML " + p.image_token}],
        **dict(options, skip_chat_template=True),
    )
except ValueError as error:
    assert "reserved image token" in str(error), error
else:
    raise AssertionError("Raw text image-token collision was accepted")
print("PASS raw text reserved-image guard")
