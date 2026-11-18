# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Weight-free checkpoint/native-vLLM capture parity, also in fresh Ray workers.

Run with the vLLM worker interpreter and --model /path/to/SFT100 --ray.
Only the model path crosses Ray; processors are constructed inside each worker.
"""

import argparse
import asyncio
import os
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image


def check(model):
    from nemo_rl.models.generation.vllm.patches import ensure_vllm_source_compat

    ensure_vllm_source_compat()
    from nemo_gym.token_id_capture.adapters.vllm import MEDIA_SPANS_FIELD
    from nemo_gym.token_id_capture.staging.records import (
        CallRecord,
        CaptureAdmission,
        RolloutReceipt,
    )
    from transformers import AutoProcessor
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.multimodal import MULTIMODAL_REGISTRY
    from vllm.multimodal.processing.context import TimingContext
    from vllm.multimodal.processing.inputs import ProcessorInputs
    from vllm.plugins import load_general_plugins

    import nemo_rl.data_plane
    from nemo_rl.data.captured_media import capture_processed_media
    from nemo_rl.data.multimodal_utils import _patchify_segments
    from nemo_rl.data_plane.adapters.noop import NoOpDataPlaneClient
    from nemo_rl.data_plane.schema import DP_TRAIN_FIELDS
    from nemo_rl.data_plane.tq_token_sink import (
        MEDIA_STAGING_FIELDS,
        STAGING_FIELDS,
        ChainPrefixCache,
    )
    from nemo_rl.experience.rollout_reassembler import RolloutReassembler
    from nemo_rl.models.generation.vllm.vllm_worker_async import (
        VllmAsyncGenerationWorkerImpl,
    )

    reference = AutoProcessor.from_pretrained(model, trust_remote_code=True)
    load_general_plugins()
    cfg = AsyncEngineArgs(
        model=model,
        trust_remote_code=True,
        tensor_parallel_size=1,
        max_model_len=8192,
        max_num_batched_tokens=8192,
        max_num_seqs=4,
        skip_mm_profiling=True,
        enable_prefix_caching=False,
        mm_processor_cache_gb=0,
        limit_mm_per_prompt={"image": 4},
        hf_overrides={
            "image_token_index": reference.image_token_id,
            "text_config": {"architectures": ["Nemotron4ForCausalLM"]},
        },
    ).create_engine_config()
    processor = MULTIMODAL_REGISTRY.create_processor(cfg.model_config)
    dp = NoOpDataPlaneClient()
    dp.register_partition(
        partition_id="staging",
        fields=STAGING_FIELDS + list(MEDIA_STAGING_FIELDS),
        num_samples=32,
        consumer_tasks=["finalize"],
    )
    dp.register_partition(
        partition_id="train",
        fields=list(DP_TRAIN_FIELDS) + ["pixel_values", "imgs_sizes", "num_frames"],
        num_samples=32,
        consumer_tasks=["train"],
    )
    worker = SimpleNamespace(
        is_model_owner=True,
        llm=SimpleNamespace(
            model_config=cfg.model_config,
            renderer=SimpleNamespace(get_mm_processor=lambda: processor),
        ),
        _chain_prefix=ChainPrefixCache(),
        _rollout_weight_version=0,
    )
    worker.install_token_capture = lambda capture: setattr(
        worker, "token_capture", capture
    )
    build_client = nemo_rl.data_plane.build_data_plane_client
    nemo_rl.data_plane.build_data_plane_client = lambda *a, **kw: dp
    try:
        columns = asyncio.run(
            VllmAsyncGenerationWorkerImpl.setup_token_capture(
                worker, {}, "staging", capture_media=True
            )
        )
    finally:
        nemo_rl.data_plane.build_data_plane_client = build_client
    assert columns.patch_size == reference.patch_size
    spec = worker._capture_nemotron4
    assert spec.spatial_merge_size == reference.spatial_merge_size

    images, reference_patches, results = [], [], []
    for width, height in [(1036, 1036), (280, 560), (777, 391), (1700, 900)]:
        y, x = np.indices((height, width))
        image = Image.fromarray(
            np.stack(
                [(x * 7 + y) % 256, (y * 3 + x) % 256, (x + y * 11) % 256], axis=-1
            ).astype(np.uint8)
        )
        images.append(image)
        ref = reference(text=reference.image_token, images=[image], return_tensors="pt")
        prompt = processor.apply(
            ProcessorInputs(
                prompt=[reference.image_token_id],
                mm_data_items=processor.info.get_data_parser().parse_mm_data(
                    {"image": [image]}
                ),
            ),
            TimingContext(enabled=False),
        )
        assert prompt["prompt_token_ids"] == ref["input_ids"][0].tolist()
        captured = capture_processed_media(
            prompt,
            prev_len=0,
            image_token_id=reference.image_token_id,
            patch_size=columns.patch_size,
            nemotron4=spec,
        )
        expected = _patchify_segments(
            [ref["pixel_values"]],
            patch_dim=columns.patch_size,
            imgs_sizes=ref["image_sizes"],
        ).to(columns.pixel_dtype)
        assert torch.equal(captured.tensors["imgs"], expected)
        reference_patches.append(expected)
        results.append(
            {
                "input": [height, width],
                "size": captured.tensors["imgs_sizes"].tolist(),
                "embedding_count": sum(n for _, n in captured.items[0].embedding_spans),
            }
        )

    records, retained, full_tokens = [], (), []
    # A retained image, a new tool crop, then a text-only continuation.
    for turn, active_images in enumerate(
        ([images[0]], [images[0], images[1]], [images[0], images[1]])
    ):
        new_image = turn < 2
        if turn == 0:
            raw_tokens = [reference.image_token_id]
        else:
            raw_tokens = (
                full_tokens + [42] + ([reference.image_token_id] if new_image else [])
            )
            # Native preprocessing expects unexpanded placeholders for retained images.
            for item in reversed(retained):
                raw_tokens[item.placeholder_offset : item.end] = [
                    reference.image_token_id
                ]
        prompt = processor.apply(
            ProcessorInputs(
                prompt=raw_tokens,
                mm_data_items=processor.info.get_data_parser().parse_mm_data(
                    {"image": active_images}
                ),
            ),
            TimingContext(enabled=False),
        )
        media = capture_processed_media(
            prompt,
            prev_len=len(full_tokens),
            retained=retained,
            image_token_id=reference.image_token_id,
            patch_size=columns.patch_size,
            nemotron4=spec,
        )
        admission = CaptureAdmission(
            capture_key="native",
            model_call_id=f"c{turn}",
            mode="text" if turn == 0 else "token_in",
            parent_call_id=records[-1].model_call_id if records else None,
            prev_len=len(full_tokens),
            required_prefix_token_ids=full_tokens,
            parent_chain_hash=records[-1].chain_hash if records else None,
        )
        coords = worker.token_capture.complete_call_from_response(
            worker.token_capture.begin_call(admission),
            {
                "prompt_token_ids": prompt["prompt_token_ids"],
                "choices": [
                    {
                        "message": {
                            "generation_token_ids": [31, 2],
                            "generation_log_probs": [-0.25, -0.5],
                        }
                    }
                ],
                MEDIA_SPANS_FIELD: [item.to_dict() for item in media.items],
            },
            attachments=media.tensors,
        )
        assert coords.disposition == "staged"
        records.append(
            CallRecord(
                **coords.model_dump(exclude={"capture_key", "disposition"}),
                mode=admission.mode,
                response_id=f"response-{turn}",
            )
        )
        retained += media.items
        full_tokens = prompt["prompt_token_ids"] + [31, 2]
    receipt = RolloutReceipt(
        capture_key="native",
        manifest=records,
        terminal_model_call_id=records[-1].model_call_id,
        terminal_selection="declared",
    )
    row = RolloutReassembler(
        dp,
        partition_id="train",
        staging_partition="staging",
        pad_token_id=0,
        max_seq_len=8192,
        capture_media=True,
        media_columns=columns,
    ).finalize_rollout("native", receipt.model_dump(), reward=1.0)
    assert row.valid, row.rejection_reason
    assert row.token_ids == full_tokens
    assert sum(row.token_mask) == 6
    assert [lp for lp, mask in zip(row.logprobs, row.token_mask) if mask] == [
        -0.25,
        -0.5,
    ] * 3
    assert torch.equal(
        row.media["pixel_values"].as_tensor(),
        torch.cat(reference_patches[:2], dim=1)[0],
    )
    return {
        "parity": results,
        "roundtrip_turns": 3,
        "pixel_dtype": str(columns.pixel_dtype),
        "patch_size": columns.patch_size,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--ray", action="store_true")
    args = parser.parse_args()
    if args.ray:
        import ray

        ray.init(
            num_cpus=4,
            num_gpus=0,
            object_store_memory=256 * 1024**2,
            _temp_dir=tempfile.mkdtemp(prefix="n4ray-"),
        )

        @ray.remote(num_cpus=2)
        class Probe:
            def run(self, model):
                os.environ["HF_MODULES_CACHE"] = tempfile.mkdtemp(prefix="n4hf-")
                return check(model)

        actors = [Probe.remote() for _ in range(2)]
        try:
            print(
                ray.get([actor.run.remote(args.model) for actor in actors]), flush=True
            )
        finally:
            ray.shutdown()
    else:
        print(check(args.model), flush=True)


if __name__ == "__main__":
    main()
