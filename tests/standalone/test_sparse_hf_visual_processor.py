import os

import torch
from PIL import Image
from transformers import AutoProcessor

from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_multimodal import (
    Nemotron4MultiModalProcessorAdapter,
)
from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_tokenization import (
    _processor_image_token_id,
)
from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_visual import (
    NemotronVisualPlan,
    _expand_visual_placeholders,
    _NemotronVisualProcessorAdapter,
)
from nemo_rl.data.energon.multimodal.types import (
    CanonicalSFTSample,
    MediaRef,
    freeze_media_metadata,
)

p = AutoProcessor.from_pretrained(
    os.environ["NM4_HF_CHECKPOINT"], trust_remote_code=True
)
a = _NemotronVisualProcessorAdapter(
    processor=p,
    max_sequence_length=524288,
    patch_dim=14,
    temporal_patch_size=1,
    prompt_format="processor_chat_template",
    visual_geometry="hf",
)
for w, h in [(1, 1), (50, 35), (1500, 900), (448, 448), (2241, 1401), (29, 29)]:
    image = Image.new("RGBA", (w, h), (150, 30, 20, 80))
    ref = MediaRef("image", image, freeze_media_metadata({"height": h, "width": w}))
    plan = a._plan_visual_occurrences(
        [(0, ref)], video_selections={}, num_tokens_available=524288, data_augment=False
    )[0]
    inputs, count = a._process_media(ref, plan, None)
    expected = p(text=p.image_token, images=[image], return_tensors="pt")
    # PackedTensor retains the unpatchified source before packing.
    pixel = inputs["pixel_values"]
    actual = pixel.tensors[0]
    torch.testing.assert_close(actual, expected["pixel_values"], rtol=0, atol=0)
    end = p.tokenizer.convert_tokens_to_ids(p.image_end_token)
    log = [
        {
            "token_ids": torch.tensor([_processor_image_token_id(p), end]),
            "token_loss_mask": torch.zeros(2, dtype=torch.long),
            "visual_placeholder_positions": [0],
        }
    ]
    _expand_visual_placeholders(
        log,
        [plan],
        image_token_id=_processor_image_token_id(p),
        image_break_token_id=p.tokenizer.convert_tokens_to_ids(p.image_break_token),
    )
    expected_tokens = p.tokenizer.encode(
        p.replace_image_token(expected, 0), add_special_tokens=False
    )
    assert log[0]["token_ids"].tolist() == expected_tokens
    assert len(expected_tokens) == plan.num_visual_tokens + 1
    assert int((log[0]["token_ids"] == _processor_image_token_id(p)).sum()) == count
    print("PASS image", w, h, "embeddings", count, "tokens", len(expected_tokens))
ref = MediaRef(
    "video_frame",
    Image.new("RGB", (640, 480)),
    freeze_media_metadata({"video_height": 480, "video_width": 640, "timestamp": 0.0}),
)
plan = a._plan_visual_occurrences(
    [(0, ref)], video_selections={}, num_tokens_available=524288, data_augment=False
)[0]
inputs, count = a._process_media(ref, plan, None)
assert count == plan.num_embeddings
print("PASS video frame", count)
# Legacy expansion remains contiguous, without row delimiter overhead.
plan = NemotronVisualPlan(0, 0, "image", ((4, 4),), (4,))
assert plan.num_visual_tokens == 4
log = [
    {
        "token_ids": torch.tensor([18, 19]),
        "token_loss_mask": torch.zeros(2, dtype=torch.long),
        "visual_placeholder_positions": [0],
    }
]
_expand_visual_placeholders(log, [plan], image_token_id=18)
assert log[0]["token_ids"].tolist() == [18, 18, 18, 18, 19]
print("PASS legacy")


for cls in (_NemotronVisualProcessorAdapter, Nemotron4MultiModalProcessorAdapter):
    adapter = cls(
        processor=p,
        max_sequence_length=524288,
        patch_dim=14,
        temporal_patch_size=1,
        prompt_format="processor_chat_template",
        visual_geometry="hf",
    )
    image = Image.new("RGBA", (225, 191), (30, 40, 90, 100))
    ref = MediaRef("image", image, freeze_media_metadata({"height": 191, "width": 225}))
    sample = CanonicalSFTSample(
        __subflavors__={},
        __key__="sparse-image",
        __restore_key__=("sparse-image",),
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image", "media_index": 0},
                    {"type": "text", "text": "Describe."},
                ],
            },
            {"role": "assistant", "content": "A test picture."},
        ],
        media=[ref],
        tools=None,
    )
    compact = adapter.preencode(sample)
    full = adapter.postencode(compact)
    ids = torch.cat([v["token_ids"] for v in full.message_log])
    assert len(ids) == compact.packing_cost, (len(ids), compact.packing_cost)
    assert int((ids == _processor_image_token_id(p)).sum()) == sum(
        v.num_embeddings for v in compact.visual_plans
    )
    assert sum(int(v["token_loss_mask"].sum()) for v in full.message_log) > 0
    print("PASS full pre/postencode", cls.__name__, len(ids))

    rendered = p.apply_chat_template(
        [
            {"role": "user", "content": p.image_token + "Describe."},
            {"role": "assistant", "content": "A test picture."},
        ],
        tokenize=False,
        add_generation_prompt=False,
    )
    reference = p(text=rendered, images=[image], return_tensors="pt")["input_ids"][0]
    print("REFERENCE", cls.__name__, len(reference), "actual", len(ids))
    assert ids.tolist() == reference.tolist(), (
        ids.tolist(),
        reference.tolist(),
        rendered,
    )
    print("PASS full reference tokens", cls.__name__)
