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

"""Inspect N4 whole-conversation tokens and independently derived loss spans.

Run inside the training environment with --config and --output. This is a CPU
check: it loads the configured processor and encoder, never model weights.
"""

import argparse
import hashlib
import html
import json
import random
import re
import struct
from copy import deepcopy
from pathlib import Path

# Forge N4 chat-template layouts with known whitespace. The encoder accepts both.
# !6136 ends every turn with "<|im_end|>\n" and keeps assistant text as is.
# !5223 omits the newline after the last turn, strips trailing whitespace from
# assistant text, and adds a newline before the tool calls and after each call.
TEMPLATE_LAYOUTS = ("!6136", "!5223")


def template_layout(processor):
    """Return the Forge layout of the processor's N4 chat template."""
    rendered = processor.apply_chat_template(
        [
            {"role": "user", "content": "N4 layout check"},
            {"role": "assistant", "content": "OK"},
        ],
        tokenize=False,
        add_generation_prompt=False,
        truncate_history_thinking=False,
        enable_thinking=False,
    )
    if isinstance(rendered, list) and len(rendered) == 1:
        rendered = rendered[0]
    if rendered.endswith("OK<|im_end|>\n"):
        return "!6136"
    if rendered.endswith("OK<|im_end|>"):
        return "!5223"
    raise ValueError(
        "Unknown N4 chat-template layout: the last assistant turn does not end "
        "with 'OK<|im_end|>' or 'OK<|im_end|>\\n'. This tool supports the Forge "
        f"layouts {TEMPLATE_LAYOUTS} only."
    )


def example_cases(thinking, layout="!6136"):
    """Small, readable fixtures with independently written supervised text.

    The expected text depends on the template layout (see TEMPLATE_LAYOUTS).
    """
    if layout not in TEMPLATE_LAYOUTS:
        raise ValueError(f"Unknown N4 chat-template layout {layout!r}.")
    trims = layout == "!5223"
    close = "</think>" if thinking else ""
    stop = "<|im_end|>"
    system = {"role": "system", "content": "You are a helpful assistant."}
    user = {"role": "user", "content": "Translate hello into Spanish."}
    cases = []

    def add(name, messages, expected, tools=None):
        payload = {"messages": messages}
        if tools is not None:
            payload["tools"] = tools
        cases.append({"name": name, "payload": payload, "expected": expected})

    add(
        "prompt-response",
        [system, user, {"role": "assistant", "content": "Hola."}],
        close + "Hola." + stop,
    )
    add(
        "implicit-system",
        [user, {"role": "assistant", "content": "Hola."}],
        close + "Hola." + stop,
    )
    add(
        "empty-response",
        [system, user, {"role": "assistant", "content": ""}],
        close + stop,
    )
    add(
        "unicode",
        [system, user, {"role": "assistant", "content": "你好，世界 🌍 café e\u0301"}],
        close + "你好，世界 🌍 café e\u0301" + stop,
    )
    add(
        "content-parts",
        [
            {"role": "system", "content": [{"type": "text", "text": "SYSTEM"}]},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "ONE"},
                    {"type": "text", "text": "TWO"},
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": "Hola."}]},
        ],
        close + "Hola." + stop,
    )
    add(
        "consecutive-assistants",
        [
            system,
            user,
            {"role": "assistant", "content": "First."},
            {"role": "assistant", "content": "Second."},
        ],
        close + "First." + stop + close + "Second." + stop,
    )
    add(
        "identical-text-everywhere",
        [
            {"role": "system", "content": "same"},
            {"role": "user", "content": "same"},
            {"role": "assistant", "content": "same"},
            {"role": "user", "content": "same"},
            {"role": "assistant", "content": "same"},
        ],
        (close + "same" + stop) * 2,
    )
    add(
        "trailing-user",
        [
            system,
            user,
            {"role": "assistant", "content": "Hola."},
            {"role": "user", "content": "Thanks."},
        ],
        close + "Hola." + stop,
    )
    add(
        "response-whitespace",
        [system, user, {"role": "assistant", "content": "\n\n Hola. \n"}],
        close + ("\n\n Hola." if trims else "\n\n Hola. \n") + stop,
    )
    reasoning = "I should translate the word." if thinking else ""
    reason_prefix = reasoning + close
    if thinking:
        add(
            "prompt-reasoning-response",
            [
                system,
                user,
                {
                    "role": "assistant",
                    "reasoning_content": reasoning,
                    "content": "Hola.",
                },
            ],
            reason_prefix + "Hola." + stop,
        )
        for leading in ["\n", "\n\n", " "]:
            add(
                "reasoning-leading-" + repr(leading),
                [
                    system,
                    user,
                    {
                        "role": "assistant",
                        "reasoning_content": leading + reasoning,
                        "content": "Hola.",
                    },
                ],
                leading + reason_prefix + "Hola." + stop,
            )
        add(
            "retained-prior-reasoning",
            [
                system,
                user,
                {
                    "role": "assistant",
                    "reasoning_content": "PRIOR",
                    "content": "First.",
                },
                {"role": "user", "content": "Continue."},
                {
                    "role": "assistant",
                    "reasoning_content": "CURRENT",
                    "content": "Second.",
                },
            ],
            "PRIOR</think>First." + stop + "CURRENT</think>Second." + stop,
        )
        add(
            "inline-reasoning",
            [
                system,
                user,
                {"role": "assistant", "content": "<think>INLINE</think>Hola."},
            ],
            "INLINE</think>Hola." + stop,
        )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Read a value.",
                "parameters": {
                    "type": "object",
                    "properties": {"key": {"type": "string"}},
                    "required": ["key"],
                },
            },
        }
    ]
    call = {
        "type": "function",
        "id": "lookup-call",
        "function": {"name": "lookup", "arguments": {"key": "hello"}},
    }
    call_text = "<tool_call>\n<function=lookup>\n<parameter=key>\nhello\n</parameter>\n</function>\n</tool_call>"
    calls_open = ""
    if trims:
        call_text += "\n"
        calls_open = "\n"
    for with_reasoning in [False, True] if thinking else [False]:
        first = {"role": "assistant", "content": "", "tool_calls": [call]}
        final = {"role": "assistant", "content": "Hola."}
        if with_reasoning:
            first["reasoning_content"] = "LOOKUP"
            final["reasoning_content"] = "ANSWER"
        expected = (
            ("LOOKUP" if with_reasoning else "")
            + close
            + calls_open
            + call_text
            + stop
            + ("ANSWER" if with_reasoning else "")
            + close
            + "Hola."
            + stop
        )
        add(
            "tool-trajectory-reasoning-" + str(with_reasoning),
            [
                system,
                user,
                first,
                {"role": "tool", "tool_call_id": "lookup-call", "content": "hola"},
                final,
            ],
            expected,
            tools,
        )
    add(
        "parallel-calls-consecutive-results",
        [
            system,
            user,
            {"role": "assistant", "content": "", "tool_calls": [call, call]},
            {"role": "tool", "tool_call_id": "lookup-call", "content": "first"},
            {"role": "tool", "tool_call_id": "lookup-call", "content": "second"},
            {"role": "assistant", "content": "Hola."},
        ],
        close + calls_open + call_text * 2 + stop + close + "Hola." + stop,
        tools,
    )
    add(
        "definitions-without-call",
        [system, user, {"role": "assistant", "content": "Hola."}],
        close + "Hola." + stop,
        tools,
    )
    add(
        "empty-reasoning-overrides-inline",
        [
            system,
            user,
            {
                "role": "assistant",
                "reasoning_content": "",
                "content": "<think>STALE</think>Hola.",
            },
        ],
        close + "Hola." + stop,
    )
    add(
        "thinking-tags-mentioned-in-response",
        [
            system,
            user,
            {"role": "assistant", "content": "The tags are <think> and </think>."},
        ],
        close + "The tags are <think> and </think>." + stop,
    )
    if thinking:
        add(
            "separate-reasoning-overrides-inline",
            [
                system,
                user,
                {
                    "role": "assistant",
                    "reasoning_content": "CURRENT",
                    "content": "<think>STALE</think>Hola.",
                },
            ],
            "CURRENT</think>Hola." + stop,
        )
        add(
            "whitespace-only-reasoning",
            [
                system,
                user,
                {"role": "assistant", "reasoning_content": " \n", "content": "Hola."},
            ],
            " \n</think>Hola." + stop,
        )
    return cases


def inspect_log(
    processor,
    messages,
    tools,
    thinking,
    log,
    expected=None,
    *,
    reasoning_effort=None,
    layout=None,
):
    """Oracle uses literal N4 role/think boundaries, not encoder mask helpers.

    layout is the Forge layout from template_layout(); it is detected when None.
    """
    if layout is None:
        layout = template_layout(processor)
    tokenizer = processor.tokenizer
    kwargs = dict(
        tokenize=False,
        truncate_history_thinking=False,
        enable_thinking=thinking,
        tools=tools or [],
    )
    if reasoning_effort is not None:
        kwargs["reasoning_effort"] = reasoning_effort
    whole = processor.apply_chat_template(
        messages, add_generation_prompt=False, **kwargs
    )
    fresh = tokenizer(whole, add_special_tokens=False, return_offsets_mapping=True)
    ids = log["token_ids"].tolist()
    mask = log["token_loss_mask"].tolist()
    assert ids == fresh["input_ids"], (
        "Encoder IDs differ from tokenizing the whole render"
    )
    decode = lambda values: tokenizer.decode(values, clean_up_tokenization_spaces=False)
    assert decode(ids) == whole, "Whole token sequence does not round-trip"
    assert len(ids) == len(mask) and set(mask) <= {0, 1}
    # Both Forge layouts put "\n" between turns; only the end of the render differs.
    assert "<|im_end|><|im_start|>" not in whole, "Turns are not separated by a newline"
    spans = []
    prefix = "<think>" if thinking else "<think></think>"
    for header in re.finditer(re.escape("<|im_start|>assistant\n"), whole):
        assert whole.startswith(prefix, header.end())
        start = header.end() + len(prefix)
        end = whole.index("<|im_end|>", start) + len("<|im_end|>")
        spans.append((start, end))
    oracle = []
    for a, b in fresh["offset_mapping"]:
        overlapping = [(lo, hi) for lo, hi in spans if a < hi and b > lo]
        assert not overlapping or any(lo <= a < b <= hi for lo, hi in overlapping), (
            "Token crosses an oracle loss boundary"
        )
        oracle.append(int(bool(overlapping)))
    assert mask == oracle, (
        "Encoder loss mask differs from independent character-span oracle"
    )
    supervised = decode([token for token, loss in zip(ids, mask, strict=True) if loss])
    if expected is not None:
        assert supervised == expected, (supervised, expected)
    boundaries = []
    assistants = [
        i for i, message in enumerate(messages) if message["role"] == "assistant"
    ]
    assert len(assistants) == len(spans)
    for index, (start, end) in zip(assistants, spans, strict=True):
        context = processor.apply_chat_template(
            messages[:index], add_generation_prompt=False, **kwargs
        )
        prompt = processor.apply_chat_template(
            messages[:index], add_generation_prompt=True, **kwargs
        )
        assert prompt.startswith(context)
        assert prompt == whole[:start], (
            "Actual generation prompt is not the masked prefix"
        )
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        assert prompt_ids == ids[: len(prompt_ids)], (
            "Prefix tokenization differs from full tokenization"
        )
        assert mask[len(prompt_ids) - 1] == 0 and mask[len(prompt_ids)] == 1
        completed = processor.apply_chat_template(
            messages[: index + 1], add_generation_prompt=False, **kwargs
        )
        # A render that ends at this turn: !6136 adds "\n" after it, !5223 does not.
        assert completed == whole[:end] + ("\n" if layout == "!6136" else "")
        boundaries.append(
            {
                "message_index": index,
                "loss_start_char": start,
                "loss_start_token": len(prompt_ids),
                "loss_end_char": end,
                "generation_prefix": prompt[len(context) :],
            }
        )
    segments = []
    left = 0
    for right in range(1, len(ids) + 1):
        if right == len(ids) or mask[right] != mask[left]:
            segments.append(
                {
                    "loss": mask[left],
                    "token_start": left,
                    "token_end": right,
                    "text": decode(ids[left:right]),
                }
            )
            left = right
    assert "".join(segment["text"] for segment in segments) == whole, (
        "Segment text sum differs from whole"
    )
    assert sum(
        segment["token_end"] - segment["token_start"] for segment in segments
    ) == len(ids)
    assert "".join(whole[a:b] for a, b in spans) == supervised
    return {
        "rendered": whole,
        "supervised": supervised,
        "token_ids": ids,
        "loss_mask": mask,
        "segments": segments,
        "generation_boundaries": boundaries,
    }


def audit_payload(
    processor, encoder, payload, expected=None, *, source_subflavors=None, layout=None
):
    from nemo_rl.data.energon.multimodal.cookers.generic import cook_conversation

    original = deepcopy(payload)
    subflavors = {"skip_chat_template": False}
    if source_subflavors is not None:
        # patch_conversation is not forwarded: it is for inline-tag vision
        # sources, and inspect_log re-derives spans from the unpatched messages.
        for key in ("enable_thinking", "reasoning_effort"):
            if key in source_subflavors:
                subflavors[key] = source_subflavors[key]
    sample = cook_conversation(
        {
            "__key__": "audit",
            "__restore_key__": ("audit",),
            "__sources__": (),
            "__subflavors__": subflavors,
            "json": payload,
        }
    )
    from nemo_rl.data.energon.multimodal.packing import (
        pack_selected_samples,
        prepare_packed_sft_batch,
    )

    preencoded = encoder.adapter.preencode(sample)
    encoded = encoder.adapter.postencode(preencoded)
    log = encoded.message_log[0]
    assert log["token_ids"].tolist() == preencoded.message_log[0]["token_ids"].tolist()
    assert (
        log["token_loss_mask"].tolist()
        == preencoded.message_log[0]["token_loss_mask"].tolist()
    )
    # Pack two copies, including per-source alignment padding, to catch mask
    # overwrites, boundary shifts, or dropped tokens after template rendering.
    padded = ((encoded.length + 127) // 128) * 128
    pack = pack_selected_samples(
        [encoded, encoded], pack_capacity=2 * padded, sequence_length_pad_multiple=128
    )
    batch = prepare_packed_sft_batch(
        [pack],
        tokenizer=processor.tokenizer,
        only_unmask_final=False,
        loss_mask_mode="precomputed",
    )
    expected_ids = (
        log["token_ids"].tolist()
        + [processor.tokenizer.pad_token_id] * (padded - encoded.length)
    ) * 2
    expected_mask = (
        log["token_loss_mask"].tolist() + [0] * (padded - encoded.length)
    ) * 2
    assert batch["input_ids"][0].tolist() == expected_ids
    assert batch["token_mask"][0].tolist() == expected_mask
    from nemo_rl.data.energon.multimodal.task_encoders.nemotron4_tokenization import (
        n4_sample_thinking_options,
        prepare_n4_conversation_thinking,
    )

    mode, reasoning_effort = n4_sample_thinking_options(sample)
    render_messages, thinking = prepare_n4_conversation_thinking(
        sample.messages, enable_thinking=mode, reasoning_effort=reasoning_effort
    )
    result = inspect_log(
        processor,
        render_messages,
        sample.tools,
        thinking,
        log,
        expected,
        reasoning_effort=reasoning_effort,
        layout=layout,
    )
    result["thinking"] = thinking
    result["reasoning_effort"] = reasoning_effort
    result["render_messages"] = render_messages
    assert payload == original
    result["postencode_and_packing_verified"] = True
    return result


def write_report(records, output):
    # Literal CR is normalized by HTML parsers; a character reference preserves
    # the exact rendered trace, including CRLF and terminal progress output.
    def escape_trace(text):
        return html.escape(text).replace("\r", "&#13;")

    output.mkdir(parents=True, exist_ok=True)
    (output / "examples.jsonl").write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    )
    sections = []
    for record in records:
        rendered_parts = []
        offset = 0
        for part in record["segments"]:
            text = part["text"]
            if part["loss"]:
                rendered_parts.append(
                    '<mark title="loss=1">' + escape_trace(text) + "</mark>"
                )
            else:
                cursor = 0
                for boundary in record["generation_boundaries"]:
                    end = boundary["loss_start_char"] - offset
                    start = end - len(boundary["generation_prefix"])
                    if 0 <= start < end <= len(text):
                        assert text[start:end] == boundary["generation_prefix"]
                        rendered_parts.append(escape_trace(text[cursor:start]))
                        rendered_parts.append(
                            '<span class="prefix" title="generation prefix; loss=0">'
                            + escape_trace(text[start:end])
                            + "</span>"
                        )
                        cursor = end
                rendered_parts.append(escape_trace(text[cursor:]))
            offset += len(text)
        assert offset == len(record["rendered"])
        trace = "".join(rendered_parts)
        boundaries = html.escape(
            json.dumps(record["generation_boundaries"], ensure_ascii=False, indent=2)
        )
        sections.append(
            f"<section><h2>{html.escape(record['name'])} — thinking={record['thinking']}</h2><p>{len(record['token_ids'])} tokens; {sum(record['loss_mask'])} supervised. All invariants passed.</p><pre>{trace}</pre><details><summary>Generation boundaries</summary><pre>{boundaries}</pre></details></section>"
        )
    (output / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>N4 mask inspection</title><style>body{max-width:1200px;margin:30px auto;font:16px system-ui;background:#fafafa}pre{white-space:pre-wrap;overflow-wrap:anywhere;padding:16px;background:white;border:1px solid #ccc}mark{background:#b9efc6;color:#111}.prefix{background:#c9e4ff;color:#111}section{margin:36px 0}</style><h1>N4 rendered conversations and loss</h1><p>Green = supervised tokens. Blue = generation prefix, masked from loss. Unhighlighted = other context. Each trace includes the entire system prompt and tool definitions. The highlighted spans concatenate with context to reproduce the whole render exactly.</p>'
        + "".join(sections)
    )


def main():
    from omegaconf import OmegaConf

    from nemo_rl.algorithms.utils import get_tokenizer
    from nemo_rl.data.energon.config import EnergonLoaderConfig
    from nemo_rl.data.energon.multimodal.task_encoders.generic_sft import (
        HFMultimodalSFTProcessorAdapter,
    )
    from nemo_rl.data.energon.sft_dataloader import _task_encoder
    from nemo_rl.utils.config import load_config, register_omegaconf_resolvers

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--sample-blend",
        action="store_true",
        help="Also audit one deterministic random row per source dataset in the configured blend.",
    )
    args = parser.parse_args()
    register_omegaconf_resolvers()
    config = OmegaConf.to_container(load_config(args.config), resolve=True)
    configured_options = deepcopy(config["data"]["energon"]["task_encoder"]["options"])
    records = []
    rejections = []
    for thinking in [True, False]:
        processor = get_tokenizer(config["policy"]["tokenizer"], get_processor=True)
        adapter = HFMultimodalSFTProcessorAdapter(
            processor=processor,
            max_sequence_length=524288,
            add_bos=False,
            add_eos=False,
            add_generation_prompt=False,
        )
        encoder = _task_encoder(
            loader_config=EnergonLoaderConfig.model_validate(config["data"]["energon"]),
            adapter=adapter,
            include_source_ids=True,
            max_sequence_length=524288,
            tokenizer=processor.tokenizer,
            only_unmask_final=False,
            mimo_role="language",
        )
        layout = template_layout(processor)
        print("TEMPLATE LAYOUT", layout, flush=True)
        for case in example_cases(thinking, layout):
            expected = case["expected"]
            payload = {**case["payload"], "enable_thinking": thinking}
            result = audit_payload(processor, encoder, payload, expected, layout=layout)
            records.append(
                {
                    "name": case["name"],
                    "thinking": thinking,
                    "input": payload,
                    **result,
                }
            )
            print("PASS", thinking, case["name"], flush=True)
        if args.sample_blend and thinking:
            blend = OmegaConf.load(config["data"]["train"]["path"])
            unique = {}
            for entry in blend.splits.train.blend_epochized:
                path = Path(entry.path)
                name = re.sub(r"\.(?:\d+|frac[\d.]+)\.jsonl$", "", path.name)
                effort = entry.get("subflavors", {}).get("reasoning_effort")
                source_mode = entry.get("subflavors", {}).get("enable_thinking")
                key = (name, effort, source_mode)
                if key not in unique or path.name.endswith(".1.jsonl"):
                    unique[key] = path
            for (name, effort, source_mode), path in sorted(
                unique.items(), key=lambda item: (item[0][0], item[0][1] or "")
            ):
                index = Path(str(path) + ".idx")
                rows = index.stat().st_size // 8 - 1
                row = random.Random(name).randrange(rows)
                with index.open("rb") as handle:
                    handle.seek(8 * row)
                    lower, upper = struct.unpack("<QQ", handle.read(16))
                with path.open("rb") as handle:
                    handle.seek(lower)
                    payload = json.loads(handle.read(upper - lower))
                try:
                    result = audit_payload(
                        processor,
                        encoder,
                        payload,
                        source_subflavors={
                            "reasoning_effort": effort,
                            "enable_thinking": source_mode,
                        },
                        layout=layout,
                    )
                except ValueError as error:
                    rejections.append(
                        {
                            "name": name,
                            "path": str(path),
                            "row": row,
                            "error": str(error),
                        }
                    )
                    print("REJECT", name, row, str(error), flush=True)
                    continue
                records.append(
                    {
                        "name": name + f":row-{row}",
                        "thinking": thinking,
                        "source": str(path),
                        "row": row,
                        "input": payload,
                        **result,
                    }
                )
                print("PASS SOURCE", name, row, len(result["token_ids"]), flush=True)
    write_report(records, args.output)
    template = processor.chat_template or processor.tokenizer.chat_template
    (args.output / "template-provenance.json").write_text(
        json.dumps(
            {
                "tokenizer_assets": config["policy"]["tokenizer"]["name"],
                "template_sha256": hashlib.sha256(template.encode()).hexdigest(),
                "processor": type(processor).__name__,
                "configured_encoder_options": configured_options,
                "thinking_policy": "row labels, then source defaults, then assistant reasoning",
                "audited_thinking_modes": [True, False],
            },
            indent=2,
        )
        + "\n"
    )
    (args.output / "rejections.json").write_text(
        json.dumps(rejections, indent=2) + "\n"
    )
    print(f"PASS {len(records)} examples: {args.output / 'index.html'}", flush=True)


if __name__ == "__main__":
    main()
