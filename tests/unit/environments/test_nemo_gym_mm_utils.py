# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import base64
import contextlib
import io
import struct
import zlib
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import (
    Image,
    ImageCms,
    ImageFile,
    ImageOps,
    UnidentifiedImageError,
    WebPImagePlugin,
)

from nemo_rl.data.multimodal_utils import (
    extract_input_media_sources_from_responses_messages,
    image_to_data_url,
    resolve_to_image,
)
from nemo_rl.environments.nemo_gym_multimodal import (
    _extract_input_images_from_message,
    _extract_static_video_messages,
    _has_image_before_first_trainable_output,
    _index_per_turn_images,
    _initial_image_request_url,
    _initial_video_request_url,
    _inject_vllm_mm_processor_kwargs,
    _make_overlength_filtered_video_example,
    _remove_vllm_mm_processor_kwargs,
    _strip_local_media_metadata,
    _without_initial_media_sources,
    normalize_media_in_examples,
)
from nemo_rl.environments.nemo_gym_request import _metadata_extra_body
from nemo_rl.environments.nemo_gym_task import get_nemo_gym_task_input


@pytest.mark.parametrize("materialized", [False, True], ids=["flat", "materialized"])
def test_media_normalization_preserves_task_envelope(tmp_path, materialized):
    image_path = tmp_path / "input.png"
    Image.new("RGB", (2, 3)).save(image_path)
    task_input = {
        "responses_create_params": {"input": [_user(str(image_path))]},
        "task_data": {"media_ref": str(image_path)},
    }
    row = (
        {
            "task_id": {"taskset": "vision:train", "task_id": "image-1"},
            "task_input": task_input,
        }
        if materialized
        else task_input
    )
    original = deepcopy(row)

    normalize_media_in_examples([row])

    converted = get_nemo_gym_task_input(row)
    source = converted["responses_create_params"]["input"][0]["content"][0]["image_url"]
    assert source.startswith("data:image/")
    assert converted["task_data"] == {"media_ref": str(image_path)}
    if materialized:
        assert row["task_id"] == original["task_id"]
        assert "responses_create_params" not in row


def test_materialized_task_video_preprocessing_updates_nested_request_only(tmp_path):
    video_path = tmp_path / "input.mp4"
    video_path.write_bytes(b"video placeholder")
    row = {
        "task_id": {"taskset": "video:train", "task_id": "video-1"},
        "task_input": {
            "responses_create_params": {
                "input": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_video",
                                "video_url": str(video_path),
                                "_video_source": str(video_path),
                            }
                        ],
                    }
                ],
                "metadata": {"extra_body": '{"seed": 11}'},
            },
            "task_data": {"verifier": "opaque"},
        },
        "_rowidx": 3,
    }
    messages, resolved_path = _extract_static_video_messages(row)
    assert resolved_path == str(video_path)
    assert messages[0]["content"][0]["type"] == "video"

    _inject_vllm_mm_processor_kwargs(row, {"video_as_images": True, "max_num_tiles": 1})
    _remove_vllm_mm_processor_kwargs(row, {"max_num_tiles"})
    _strip_local_media_metadata(row)
    assert _metadata_extra_body(row) == {
        "seed": 11,
        "mm_processor_kwargs": {"video_as_images": True},
    }
    part = row["task_input"]["responses_create_params"]["input"][0]["content"][0]
    assert "_video_source" not in part

    filtered = _make_overlength_filtered_video_example(row)
    assert filtered["task_id"] == row["task_id"]
    assert filtered["_rowidx"] == 3
    assert filtered["task_input"]["task_data"] == {"verifier": "opaque"}
    assert "responses_create_params" not in filtered
    assert (
        filtered["task_input"]["responses_create_params"]["input"][0]["content"][0][
            "type"
        ]
        == "input_text"
    )
    assert part["type"] == "input_video"


def _image(size: tuple[int, int]) -> str:
    """Return a data URL for a solid RGB image of the given size."""
    return image_to_data_url(Image.new("RGB", size))


def _user(*data_urls: str) -> dict:
    return {
        "role": "user",
        "content": [{"type": "input_image", "image_url": url} for url in data_urls],
    }


def _assistant(token_ids: list[int]) -> dict:
    return {"role": "assistant", "generation_token_ids": token_ids}


def test_extract_input_images_handles_flat_and_dict_image_url():
    item = {
        "role": "user",
        "content": [
            {"type": "input_image", "image_url": _image((2, 2))},
            {"type": "input_image", "image_url": {"url": _image((3, 3))}},
            {"type": "input_text", "text": "ignore me"},
        ],
    }
    images = _extract_input_images_from_message(item)
    assert [img.size for img in images] == [(2, 2), (3, 3)]


def test_extract_input_images_returns_empty_for_string_content():
    assert _extract_input_images_from_message({"role": "user", "content": "hi"}) == []
    assert _extract_input_images_from_message({"role": "user"}) == []


def test_extract_input_images_ignores_text_function_call_output():
    item = {
        "type": "function_call_output",
        "call_id": "c1",
        "output": '{"ok": true}',
    }
    assert _extract_input_images_from_message(item) == []

    item["output"] = "Tool failed to create result.png"
    assert _extract_input_images_from_message(item) == []

    item["output"] = "https://example.com/a-result-that-is-text"
    assert _extract_input_images_from_message(item) == []

    item["output"] = "file:///tmp/a-result-that-is-text"
    assert _extract_input_images_from_message(item) == []


@pytest.mark.parametrize("error_type", [FileNotFoundError, OSError, ValueError])
def test_extract_input_images_rejects_unresolvable_declared_sources(
    monkeypatch, error_type
):
    def fail_to_resolve(_source):
        raise error_type("missing image")

    monkeypatch.setattr(
        "nemo_rl.environments.nemo_gym_multimodal.resolve_to_image",
        fail_to_resolve,
    )
    item = {
        "role": "user",
        "content": [{"type": "input_image", "image_url": "file:///missing/image.png"}],
    }

    with pytest.raises(error_type, match="missing image"):
        _index_per_turn_images([_assistant([1])], input_messages=[item])


def test_pretrainable_tool_output_accepts_only_inline_images():
    trainable_output = _assistant([1, 2])

    assert _has_image_before_first_trainable_output(
        [
            {"type": "function_call_output", "output": _image((2, 2))},
            trainable_output,
        ]
    )
    for output in (
        "https://example.com/tool-output",
        "file:///tmp/tool-output",
        '{"x": 0.5, "y": 0.5}',
    ):
        assert not _has_image_before_first_trainable_output(
            [
                {"type": "function_call_output", "output": output},
                trainable_output,
            ]
        )


@pytest.mark.parametrize("source", ["https://example.com/result", "file:///tmp/result"])
def test_text_tool_output_preserves_initial_images(monkeypatch, source):
    from nemo_rl.environments import nemo_gym_multimodal

    resolve_to_image = nemo_gym_multimodal.resolve_to_image

    def reject_text_source(image_source):
        assert image_source != source, "a text tool output must not be resolved"
        return resolve_to_image(image_source)

    monkeypatch.setattr(nemo_gym_multimodal, "resolve_to_image", reject_text_source)
    output = [{"type": "function_call_output", "output": source}, _assistant([1])]
    assert _extract_input_images_from_message(output[0]) == []
    assert not _has_image_before_first_trainable_output(output)
    per_turn = _index_per_turn_images(output, input_messages=[_user(_image((2, 2)))])
    assert [[image.size for image in turn] for turn in per_turn] == [[(2, 2)]]


def test_index_per_turn_images_bins_images():
    output = [
        _user(_image((2, 2))),
        _assistant([1, 2]),
        _user(_image((3, 3)), _image((4, 4))),
        _assistant([3, 4]),
    ]
    per_turn = _index_per_turn_images(output)

    assert len(per_turn) == 2
    assert [img.size for img in per_turn[0]] == [(2, 2)]
    assert [img.size for img in per_turn[1]] == [(3, 3), (4, 4)]


def test_index_per_turn_images_seeds_first_turn_from_input_messages():
    input_messages = [_user(_image((2, 2)))]
    output = [_assistant([1, 2])]

    per_turn = _index_per_turn_images(output, input_messages=input_messages)

    assert len(per_turn) == 1
    assert [img.size for img in per_turn[0]] == [(2, 2)]


def test_index_per_turn_images_text_only_rollout_yields_empty_buckets():
    output = [
        {"role": "user", "content": "solve this"},
        _assistant([1, 2]),
        {"role": "user", "content": "and this"},
        _assistant([3, 4]),
    ]
    assert _index_per_turn_images(output) == [[], []]


def test_index_per_turn_images_assigns_tool_result_image_to_next_turn():
    """A tool-result image contributes to the following assistant turn."""
    output = [
        _user(_image((2, 2))),
        _assistant([1, 2]),
        {"type": "function_call_output", "output": _image((5, 5))},
        _assistant([3, 4]),
    ]
    per_turn = _index_per_turn_images(output)

    assert len(per_turn) == 2
    assert [img.size for img in per_turn[0]] == [(2, 2)]
    assert [img.size for img in per_turn[1]] == [(5, 5)]


def test_index_per_turn_images_aligns_with_postprocess_skip_of_empty_generations():
    """Turns skipped by the postprocess loop must not consume an image bucket.

    ``_postprocess_nemo_gym_to_nemo_rl_result`` skips output items whose
    ``generation_token_ids`` is present but empty, so the bucket list must skip
    them too or every later turn is attached to the wrong images.
    """
    output = [
        _user(_image((2, 2))),
        _assistant([]),  # all-EOS generation, skipped by the postprocess loop
        _user(_image((6, 6))),
        _assistant([7, 8]),
    ]
    per_turn = _index_per_turn_images(output)

    assert len(per_turn) == 1
    assert [img.size for img in per_turn[0]] == [(2, 2), (6, 6)]


def test_index_per_turn_images_flushes_on_non_assistant_trainable_item():
    """Trainable items whose role is not ``assistant`` (reasoning-only responses,
    function_call items) still carry ``generation_token_ids`` and are treated as
    turns by the postprocess loop. The per-turn image bucket must flush for them
    too, or the batched flatten path will see a ``PackedTensor`` for turns
    where the model produced a normal assistant message and a missing key for
    turns where it produced only reasoning — crashing
    ``PackedTensor.flattened_concat`` on the None entry.
    """
    reasoning_only = {"type": "reasoning", "generation_token_ids": [9, 10]}
    output = [
        _user(_image((2, 2))),
        reasoning_only,
    ]
    per_turn = _index_per_turn_images(output)

    assert len(per_turn) == 1
    assert [img.size for img in per_turn[0]] == [(2, 2)]


def test_index_per_turn_images_flushes_on_function_call_trainable_item():
    """Same as the reasoning-only case, but for tool-calling turns where the
    model call's last output item is a ``function_call`` (no ``role`` field)."""
    function_call = {
        "type": "function_call",
        "name": "tool",
        "arguments": "{}",
        "call_id": "c1",
        "generation_token_ids": [11, 12],
    }
    output = [
        _user(_image((2, 2))),
        function_call,
        {"type": "function_call_output", "output": _image((5, 5)), "call_id": "c1"},
        _assistant([13, 14]),
    ]
    per_turn = _index_per_turn_images(output)

    assert len(per_turn) == 2
    assert [img.size for img in per_turn[0]] == [(2, 2)]
    assert [img.size for img in per_turn[1]] == [(5, 5)]


def test_without_initial_media_sources_strips_videos_and_images_in_order():
    """Video parts must be de-duplicated alongside images, in encounter order."""
    image_url = _image((2, 2))
    video_url = "data:video/mp4;base64,dG95"
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "input_video", "video_url": video_url},
                {"type": "input_image", "image_url": image_url},
                {"type": "input_text", "text": "What is shown?"},
            ],
        }
    ]
    initial_sources = extract_input_media_sources_from_responses_messages(messages)
    assert initial_sources == [("video", video_url), ("image", image_url)]

    filtered, fully_consumed = _without_initial_media_sources(messages, initial_sources)

    assert fully_consumed is True
    assert filtered[0]["content"] == [{"type": "input_text", "text": "What is shown?"}]
    # The caller's messages must not be mutated in place.
    assert len(messages[0]["content"]) == 3


def test_without_initial_media_sources_keeps_media_the_agent_added():
    """Only the ordered prefix of initial sources is removed; extras survive."""
    initial_image = _image((2, 2))
    agent_image = _image((4, 4))
    messages = [
        {
            "role": "user",
            "content": [{"type": "input_image", "image_url": initial_image}],
        },
        {
            "role": "user",
            "content": [{"type": "input_image", "image_url": agent_image}],
        },
    ]

    filtered, fully_consumed = _without_initial_media_sources(
        messages, [("image", initial_image)]
    )

    assert fully_consumed is True
    assert filtered[0]["content"] == []
    assert filtered[1]["content"] == [{"type": "input_image", "image_url": agent_image}]


def test_without_initial_media_sources_reports_unconsumed_sources():
    """A source that never appears leaves the consumed flag False."""
    filtered, fully_consumed = _without_initial_media_sources(
        [{"role": "user", "content": [{"type": "input_text", "text": "hi"}]}],
        [("image", "data:image/png;base64,AA")],
    )

    assert fully_consumed is False
    assert filtered[0]["content"] == [{"type": "input_text", "text": "hi"}]


def test_without_initial_media_sources_passes_through_non_list_messages():
    assert _without_initial_media_sources("not-a-list", []) == ("not-a-list", False)


def test_initial_image_request_url_sends_only_plain_rgb_pngs_as_file_urls(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    plain, tagged, rgba, jpeg = (root / f for f in ("a.png", "b.png", "c.png", "d.jpg"))
    outside = tmp_path / "e.png"
    escaped = root / "has #.png"
    symlink = root / "outside.png"
    symlink.symlink_to(outside)
    for path in (plain, jpeg, outside, escaped):
        Image.new("RGB", (2, 2)).save(path)
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation
    Image.new("RGB", (2, 2)).save(tagged, exif=exif)
    Image.new("RGBA", (2, 2)).save(rgba)
    urls = [
        _initial_image_request_url(str(path), allowed_local_media_path=str(root))
        for path in (plain, tagged, rgba, jpeg, outside, escaped, symlink)
    ]
    assert urls[0] == plain.resolve().as_uri()
    assert all(url.startswith("data:image/") for url in urls[1:])


def _make_png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _inject_png_chunk_after_ihdr(
    png_bytes: bytes, chunk_type: bytes, data: bytes
) -> bytes:
    # 8-byte PNG signature + 25-byte IHDR chunk (4 len + 4 type + 13 body + 4 CRC).
    return png_bytes[:33] + _make_png_chunk(chunk_type, data) + png_bytes[33:]


def _inject_png_chunk_before_iend(
    png_bytes: bytes, chunk_type: bytes, data: bytes
) -> bytes:
    # Trailing IEND chunk is always 12 bytes (len=0 + b"IEND" + 4-byte CRC).
    assert png_bytes[-12:] == _make_png_chunk(b"IEND", b"")
    return png_bytes[:-12] + _make_png_chunk(chunk_type, data) + png_bytes[-12:]


def _vllm_equivalent_image_decode(url_or_path: str | Path) -> Image.Image:
    """Mirror vLLM's ImageMediaIO.load_file / load_base64 decode pipeline."""
    if isinstance(url_or_path, Path):
        data = url_or_path.read_bytes()
    elif url_or_path.startswith("data:"):
        _, encoded = url_or_path.split(",", 1)
        data = base64.b64decode(encoded)
    elif url_or_path.startswith("file://"):
        data = Path(url_or_path.removeprefix("file://")).read_bytes()
    else:
        data = Path(url_or_path).read_bytes()
    image = Image.open(io.BytesIO(data))
    with contextlib.suppress(Exception):
        transposed = ImageOps.exif_transpose(image)
        if transposed is not None:
            image = transposed
    image.load()
    has_transparency = image.mode in ("RGBA", "LA", "PA") or "transparency" in getattr(
        image, "info", {}
    )
    if has_transparency:
        if image.mode != "RGBA":
            image = image.convert("RGBA")
        composited = Image.new("RGB", image.size, (255, 255, 255))
        composited.paste(image, mask=image.split()[3])
        return composited
    if image.mode == "RGB":
        return image
    return image.convert("RGB")


def test_initial_image_request_url_passes_through_allowlisted_file_urls(
    tmp_path, monkeypatch
):
    root = tmp_path / "root"
    sibling = tmp_path / "root_evil"
    root.mkdir()
    sibling.mkdir()

    jpg = root / "frame_0001.jpg"
    jpeg = root / "frame_0002.JPEG"
    png = root / "sub" / "frame_0003.png"
    png.parent.mkdir()
    webp = root / "frame_0004.webp"
    outside = tmp_path / "outside.jpg"
    sibling_img = sibling / "sneaky.jpg"
    escaped = root / "has #.jpg"
    symlink_outside = root / "escape.jpg"
    symlink_inside = root / "alias.jpg"
    symlink_outside.symlink_to(outside)
    symlink_inside.symlink_to(jpg)
    for path in (jpg, jpeg, png, webp, outside, sibling_img, escaped):
        Image.new("RGB", (4, 6), color=(10, 20, 30)).save(path)

    # Allowlisted valid RGB file:// images must only read headers — never decode
    # pixels or re-encode to base64.
    for target, attr in (
        (ImageFile.ImageFile, "load"),
        (WebPImagePlugin.WebPImageFile, "load"),
    ):
        monkeypatch.setattr(
            target,
            attr,
            lambda *args, **kwargs: pytest.fail(
                "allowlisted file:// image URL must not decode pixels"
            ),
        )
    monkeypatch.setattr(
        "nemo_rl.environments.nemo_gym_multimodal.resolve_to_image",
        lambda *args, **kwargs: pytest.fail(
            "allowlisted file:// image URL must not call resolve_to_image"
        ),
    )
    monkeypatch.setattr(
        "nemo_rl.environments.nemo_gym_multimodal.image_to_data_url",
        lambda *args, **kwargs: pytest.fail(
            "allowlisted file:// image URL must not base64-encode"
        ),
    )
    for path in (jpg, jpeg, png, webp):
        assert (
            _initial_image_request_url(
                "file://" + str(path), allowed_local_media_path=str(root)
            )
            == path.resolve().as_uri()
        )
    assert (
        _initial_image_request_url(
            "file://" + str(symlink_inside), allowed_local_media_path=str(root)
        )
        == jpg.resolve().as_uri()
    )
    assert (
        _initial_image_request_url(
            "https://example.com/frame.jpg", allowed_local_media_path=str(root)
        )
        == "https://example.com/frame.jpg"
    )
    assert (
        _initial_image_request_url(
            "data:image/png;base64,AA", allowed_local_media_path=str(root)
        )
        == "data:image/png;base64,AA"
    )

    monkeypatch.undo()

    # Out-of-root, symlink escape, sibling-prefix, escaped, or unconfigured
    # allowlist fall back to base64 inlining.
    fallback_cases = [
        ("file://" + str(outside), str(root)),
        ("file://" + str(sibling_img), str(root)),
        ("file://" + str(symlink_outside), str(root)),
        ("file://" + str(escaped), str(root)),
        (escaped.resolve().as_uri(), str(root)),
        ("file://" + str(jpg), None),
        ("file://" + str(jpg), ""),
    ]
    for source, allowlist in fallback_cases:
        result = _initial_image_request_url(source, allowed_local_media_path=allowlist)
        assert result.startswith("data:image/"), (source, allowlist)

    with pytest.raises(FileNotFoundError):
        _initial_image_request_url(
            "file://" + str(root / "missing.jpg"),
            allowed_local_media_path=str(root),
        )


def test_initial_image_request_url_validates_file_url_headers_and_falls_back(tmp_path):
    root = tmp_path / "root"
    root.mkdir()

    arr = np.arange(8 * 12 * 3, dtype=np.uint8).reshape(8, 12, 3)
    rgb = Image.fromarray(arr, mode="RGB")

    # Unsupported extension with valid image -> driver normalizes to data URL.
    bmp = root / "valid.bmp"
    rgb.save(bmp, format="BMP")

    # Extension / container format mismatch -> driver normalizes to data URL.
    base_png_path = root / "base.png"
    rgb.save(base_png_path, format="PNG")
    base_png_bytes = base_png_path.read_bytes()
    png_named_jpg = root / "actually_png.jpg"
    png_named_jpg.write_bytes(base_png_bytes)

    # Non-RGB modes and RGB PNG with tRNS transparency -> driver normalizes.
    rgba_png = root / "rgba.png"
    Image.new("RGBA", (8, 8), color=(10, 20, 30, 128)).save(rgba_png, format="PNG")
    rgba_webp = root / "rgba.webp"
    Image.new("RGBA", (8, 8), color=(10, 20, 30, 128)).save(rgba_webp, format="WEBP")
    cmyk_jpg = root / "cmyk.jpg"
    Image.new("CMYK", (8, 8), color=(10, 20, 30, 40)).save(cmyk_jpg, format="JPEG")
    gray_jpg = root / "gray.jpg"
    Image.new("L", (8, 8), color=128).save(gray_jpg, format="JPEG")
    rgb_trns_png = root / "rgb_trns.png"
    rgb_trns_png.write_bytes(
        _inject_png_chunk_after_ihdr(
            base_png_bytes, b"tRNS", struct.pack(">HHH", 0, 1, 2)
        )
    )

    # EXIF and XMP orientation != 1 -> driver normalizes.
    exif6 = Image.Exif()
    exif6[0x0112] = 6
    exif6_jpg = root / "exif6.jpg"
    rgb.save(exif6_jpg, format="JPEG", exif=exif6)
    exif6_webp = root / "exif6.webp"
    rgb.save(exif6_webp, format="WEBP", exif=exif6)
    exif6_png = root / "exif6.png"
    rgb.save(exif6_png, format="PNG", exif=exif6)
    exif6_after_idat_png = root / "exif6_after_idat.png"
    exif6_after_idat_png.write_bytes(
        _inject_png_chunk_before_iend(base_png_bytes, b"eXIf", exif6.tobytes()[6:])
    )

    xmp_doc = (
        b"<x:xmpmeta><rdf:RDF>"
        b'<rdf:Description tiff:Orientation="6"/>'
        b"</rdf:RDF></x:xmpmeta>"
    )
    base_jpg_path = root / "base.jpg"
    rgb.save(base_jpg_path, format="JPEG")
    base_jpg_bytes = base_jpg_path.read_bytes()
    xmp_payload = b"http://ns.adobe.com/xap/1.0/\x00" + xmp_doc
    app1_xmp = b"\xff\xe1" + struct.pack(">H", len(xmp_payload) + 2) + xmp_payload
    xmp6_jpg = root / "xmp6.jpg"
    xmp6_jpg.write_bytes(base_jpg_bytes[:2] + app1_xmp + base_jpg_bytes[2:])
    xmp6_webp = root / "xmp6.webp"
    rgb.save(xmp6_webp, format="WEBP", xmp=xmp_doc)
    xmp6_after_idat_png = root / "xmp6_after_idat.png"
    xmp6_after_idat_png.write_bytes(
        _inject_png_chunk_before_iend(
            base_png_bytes, b"iTXt", b"XML:com.adobe.xmp\x00\x00\x00\x00\x00" + xmp_doc
        )
    )

    # Animated WebP -> driver normalizes.
    anim_webp = root / "anim.webp"
    rgb.save(
        anim_webp,
        format="WEBP",
        save_all=True,
        append_images=[Image.new("RGB", (12, 8), color=(255, 0, 0))],
    )

    fallback_paths = [
        bmp,
        png_named_jpg,
        rgba_png,
        rgba_webp,
        cmyk_jpg,
        gray_jpg,
        rgb_trns_png,
        exif6_jpg,
        exif6_webp,
        exif6_png,
        exif6_after_idat_png,
        xmp6_jpg,
        xmp6_webp,
        xmp6_after_idat_png,
        anim_webp,
    ]
    for path in fallback_paths:
        url = _initial_image_request_url(
            "file://" + str(path), allowed_local_media_path=str(root)
        )
        assert url.startswith("data:image/png;base64,"), path.name

    # Non-image and corrupt/truncated files must fail up front on the driver
    # instead of passing through as file:// to vLLM.
    non_image_txt = root / "notes.txt"
    non_image_txt.write_text("not an image")
    corrupt_jpg = root / "corrupt.jpg"
    corrupt_jpg.write_bytes(b"not a real jpeg")
    empty_png = root / "empty.png"
    empty_png.write_bytes(b"")

    rng = np.random.default_rng(7)
    large_rgb = Image.fromarray(
        rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8), mode="RGB"
    )
    full_jpg = root / "full.jpg"
    large_rgb.save(full_jpg, format="JPEG", quality=85)
    trunc_jpg = root / "trunc.jpg"
    trunc_jpg.write_bytes(full_jpg.read_bytes()[: len(full_jpg.read_bytes()) // 2])

    full_png = root / "full.png"
    large_rgb.save(full_png, format="PNG")
    trunc_png = root / "trunc.png"
    trunc_png.write_bytes(full_png.read_bytes()[: len(full_png.read_bytes()) // 2])

    full_webp = root / "full.webp"
    large_rgb.save(full_webp, format="WEBP", quality=85)
    trunc_webp = root / "trunc.webp"
    trunc_webp.write_bytes(full_webp.read_bytes()[: len(full_webp.read_bytes()) // 2])

    for bad_path, exc_type in (
        (non_image_txt, UnidentifiedImageError),
        (corrupt_jpg, UnidentifiedImageError),
        (empty_png, UnidentifiedImageError),
        (trunc_jpg, OSError),
        (trunc_png, OSError),
        (trunc_webp, OSError),
    ):
        with pytest.raises(exc_type):
            _initial_image_request_url(
                "file://" + str(bad_path), allowed_local_media_path=str(root)
            )


def test_initial_image_request_url_file_passthrough_matches_vllm_and_training_decode(
    tmp_path,
):
    root = tmp_path / "root"
    root.mkdir()

    arr = np.arange(8 * 12 * 3, dtype=np.uint8).reshape(8, 12, 3)
    rgb = Image.fromarray(arr, mode="RGB")
    exif1 = Image.Exif()
    exif1[0x0112] = 1
    srgb_icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()

    passthrough_specs: tuple[tuple[str, dict[str, Any]], ...] = (
        ("baseline.jpg", {"format": "JPEG", "quality": 90}),
        ("progressive.jpeg", {"format": "JPEG", "progressive": True}),
        ("uppercase.JPG", {"format": "JPEG", "exif": exif1}),
        ("plain.png", {"format": "PNG"}),
        ("icc.png", {"format": "PNG", "icc_profile": srgb_icc}),
        ("lossy.webp", {"format": "WEBP", "quality": 90}),
        ("lossless.webp", {"format": "WEBP", "lossless": True, "exif": exif1}),
    )
    passthrough_paths = []
    for name, save_kwargs in passthrough_specs:
        path = root / name
        rgb.save(path, **save_kwargs)
        passthrough_paths.append(path)

    # PNG with standard non-transforming color/physical chunks also passes through.
    png_with_chunks = root / "srgb_gama_phys.png"
    base_png = (root / "plain.png").read_bytes()
    chunked = _inject_png_chunk_after_ihdr(base_png, b"sRGB", b"\x00")
    chunked = _inject_png_chunk_after_ihdr(chunked, b"gAMA", struct.pack(">I", 45455))
    chunked = _inject_png_chunk_after_ihdr(
        chunked, b"pHYs", struct.pack(">IIB", 2835, 2835, 1)
    )
    png_with_chunks.write_bytes(chunked)
    passthrough_paths.append(png_with_chunks)

    for path in passthrough_paths:
        url = _initial_image_request_url(
            "file://" + str(path), allowed_local_media_path=str(root)
        )
        assert url == path.resolve().as_uri(), path.name
        vllm_pixels = np.asarray(_vllm_equivalent_image_decode(url))
        training_pixels = np.asarray(resolve_to_image("file://" + str(path)))
        assert np.array_equal(vllm_pixels, training_pixels), path.name

    # Cases where raw vLLM decode diverges from resolve_to_image must fall back
    # to driver normalization instead of passing through as file://.
    exif6 = Image.Exif()
    exif6[0x0112] = 6
    rotated_jpg = root / "rotated.jpg"
    rgb.save(rotated_jpg, format="JPEG", exif=exif6)
    rotated_png = root / "rotated_after_idat.png"
    rotated_png.write_bytes(
        _inject_png_chunk_before_iend(base_png, b"eXIf", exif6.tobytes()[6:])
    )
    rgba_png = root / "alpha.png"
    Image.new("RGBA", (8, 8), color=(10, 20, 30, 128)).save(rgba_png, format="PNG")
    rgba_webp = root / "alpha.webp"
    Image.new("RGBA", (8, 8), color=(10, 20, 30, 128)).save(rgba_webp, format="WEBP")

    for path in (rotated_jpg, rotated_png, rgba_png, rgba_webp):
        training_pixels = np.asarray(resolve_to_image("file://" + str(path)))
        raw_vllm_pixels = np.asarray(_vllm_equivalent_image_decode(path))
        assert not np.array_equal(raw_vllm_pixels, training_pixels), path.name

        normalized_url = _initial_image_request_url(
            "file://" + str(path), allowed_local_media_path=str(root)
        )
        assert normalized_url.startswith("data:image/png;base64,"), path.name
        normalized_vllm_pixels = np.asarray(
            _vllm_equivalent_image_decode(normalized_url)
        )
        assert np.array_equal(normalized_vllm_pixels, training_pixels), path.name

    # RGB PNG with tRNS also diverges under vLLM white-background compositing
    # and must not pass through as file:// (falls back to driver encoding).
    trns_png = root / "trns.png"
    trns_png.write_bytes(
        _inject_png_chunk_after_ihdr(base_png, b"tRNS", struct.pack(">HHH", 0, 1, 2))
    )
    assert not np.array_equal(
        np.asarray(_vllm_equivalent_image_decode(trns_png)),
        np.asarray(resolve_to_image("file://" + str(trns_png))),
    )
    assert _initial_image_request_url(
        "file://" + str(trns_png), allowed_local_media_path=str(root)
    ).startswith("data:image/png;base64,")


def test_initial_video_request_url_allows_local_videos_under_root(
    tmp_path, monkeypatch
):
    root = tmp_path / "root"
    sibling = tmp_path / "root_evil"
    root.mkdir()
    sibling.mkdir()

    mp4 = root / "clip.mp4"
    nested_mkv = root / "sub" / "clip.mkv"
    nested_mkv.parent.mkdir()
    outside = tmp_path / "outside.mp4"
    sibling_mp4 = sibling / "sneaky.mp4"
    escaped = root / "has #.mp4"
    symlink_outside = root / "escape.mp4"
    symlink_inside = root / "alias.mp4"
    bad_ext = root / "notes.txt"
    for path in (mp4, nested_mkv, outside, sibling_mp4, escaped, bad_ext):
        path.write_bytes(b"toy-video")
    symlink_outside.symlink_to(outside)
    symlink_inside.symlink_to(mp4)

    # Allowlisted local videos (plain path or file:// URL) must not base64-encode.
    monkeypatch.setattr(
        "nemo_rl.environments.nemo_gym_multimodal.video_path_to_data_url",
        lambda *args, **kwargs: pytest.fail(
            "allowlisted local video must not base64-encode"
        ),
    )
    assert (
        _initial_video_request_url(str(mp4), allowed_local_media_path=str(root))
        == mp4.resolve().as_uri()
    )
    assert (
        _initial_video_request_url(
            "file://" + str(mp4), allowed_local_media_path=str(root)
        )
        == mp4.resolve().as_uri()
    )
    assert (
        _initial_video_request_url(str(nested_mkv), allowed_local_media_path=str(root))
        == nested_mkv.resolve().as_uri()
    )
    assert (
        _initial_video_request_url(
            str(symlink_inside), allowed_local_media_path=str(root)
        )
        == mp4.resolve().as_uri()
    )
    assert (
        _initial_video_request_url(
            "https://example.com/clip.mp4", allowed_local_media_path=str(root)
        )
        == "https://example.com/clip.mp4"
    )
    assert (
        _initial_video_request_url(
            "data:video/mp4;base64,AA", allowed_local_media_path=str(root)
        )
        == "data:video/mp4;base64,AA"
    )

    monkeypatch.undo()

    # Out-of-root, symlink escape, sibling-prefix, escaped, or unconfigured
    # allowlist fall back to base64 inlining.
    fallback_cases = [
        (str(outside), str(root)),
        ("file://" + str(outside), str(root)),
        (str(sibling_mp4), str(root)),
        (str(symlink_outside), str(root)),
        ("file://" + str(symlink_outside), str(root)),
        (str(escaped), str(root)),
        (escaped.resolve().as_uri(), str(root)),
        (str(mp4), None),
        ("file://" + str(mp4), None),
    ]
    for source, allowlist in fallback_cases:
        result = _initial_video_request_url(source, allowed_local_media_path=allowlist)
        assert result.startswith("data:video/mp4;base64,"), (source, allowlist)

    with pytest.raises(ValueError, match="Unsupported video extension"):
        _initial_video_request_url(str(bad_ext), allowed_local_media_path=str(root))

    with pytest.raises(FileNotFoundError):
        _initial_video_request_url(
            str(root / "missing.mp4"), allowed_local_media_path=str(root)
        )
