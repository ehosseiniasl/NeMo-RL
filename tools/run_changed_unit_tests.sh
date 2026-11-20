#!/usr/bin/env bash
set -euo pipefail

: "${TEST_CHANGED_FILES:?This job has no changed unit-test files}"

test_files=()
while IFS= read -r path; do
    [[ -n "$path" ]] || continue
    [[ "$path" == tests/unit/*/test*.py || "$path" == tests/unit/test*.py ]] || {
        echo "Invalid changed unit-test path: $path" >&2
        exit 2
    }
    [[ -f "$path" ]] || { echo "Changed test file not found: $path" >&2; exit 2; }
    test_files+=("unit/${path#tests/unit/}")
done <<< "$TEST_CHANGED_FILES"

((${#test_files[@]})) || { echo "No changed unit-test files were provided" >&2; exit 2; }

uv sync --group test --extra mcore
# The public and internal CUTLASS wheels overlap. Install the internal wheel
# last, as in docker/Dockerfile's MCore actor venvs, to avoid a mixed module tree.
uv sync --frozen --group test --extra mcore --reinstall-package nvidia-cutlass-dsl-internal
# Exact temporary exclusions; keep the rest of each module and bucket enabled.
excluded_tests=(
    # Fresh MCore venv bootstrap intermittently exits 141 in CI.
    tests/unit/distributed/test_virtual_cluster.py::test_mcore_py_executable
    # Pinned-MCore compatibility follow-up: https://gitlab-master.nvidia.com/dl/nemo/rl/-/issues/3
    tests/unit/models/generation/test_megatron_generation_utils.py::test_build_image_config_carries_hf_dynamic_resolution_contract
    tests/unit/models/generation/test_megatron_generation_utils.py::test_build_image_config_only_infers_standard_model_length
    tests/unit/models/generation/test_megatron_generation_utils.py::test_build_image_config_model_length_override_precedes_processor
    tests/unit/models/generation/test_megatron_generation_utils.py::test_pinned_megatron_core_has_the_token_capture_hooks
    'tests/unit/models/policy/test_megatron_worker.py::test_megatron_policy_generation[2gpu_dp2_megatron]'
    'tests/unit/models/policy/test_megatron_worker.py::test_megatron_policy_generation[2gpu_tp2_megatron]'
    tests/unit/single_controller/test_setup.py::test_minf_image_preprocessing_emits_float32_pixels
    # The pinned MCore enable_batch_invariant_mode takes no collective argument.
    tests/unit/models/megatron/test_zero_train_gen_mismatch_logprob.py::test_logprob_forward_matches_generation_and_backward_matches_preset_off
    # Omni context-parallel sequence boundaries on the pinned MCore and Bridge: cu_seqlens_q is
    # left on the CPU, or holds the padded lengths. Also fails on the production pins.
    tests/unit/models/megatron/test_nemotron_omni_model.py::test_nemotron_omni_cp2_multimodal_dedup_parity
    tests/unit/models/megatron/test_nemotron_omni_model.py::test_nemotron_omni_padded_multirow_attention_forward_backward
    tests/unit/models/megatron/test_nemotron_omni_model.py::test_nemotron_omni_pp2_scheduled_forward_contract
    tests/unit/models/megatron/test_nemotron_omni_model.py::test_nemotron_omni_cp2_mtp_multimodal_logprob_forward
    # Legacy media-contract follow-up: https://gitlab-master.nvidia.com/dl/nemo/rl/-/issues/4
    tests/unit/data/test_energon_nemotron_sft.py::test_wds_image_bytes_are_decoded_only_after_selection
    tests/unit/data/test_energon_nemotron_sft.py::test_wds_video_bytes_are_decoded_only_after_selection
    tests/unit/data/test_energon_nemotron_sft.py::test_image_cost_is_predicted_before_processing_and_checked_after
    tests/unit/data/test_energon_nemotron_sft.py::test_multiple_images_keep_source_order
    tests/unit/data/test_energon_nemotron_sft.py::test_video_temporal_cost_uses_tubelets_without_opening_media_early
    tests/unit/data/test_energon_nemotron_sft.py::test_postencode_rejects_changed_image_expansion
    tests/unit/data/test_energon_nemotron_omni.py::test_audio_width_is_predicted_without_processing_payload
    tests/unit/data/test_energon_nemotron_omni.py::test_mixed_image_audio_order_and_fields_are_preserved
)
pytest_args=(--include-mcore)
for test_id in "${excluded_tests[@]}"; do
    pytest_args+=("--deselect=$test_id")
done

# Keep the repaired environment intact and include MCore tests in every bucket.
uv run --no-sync --group test --extra mcore bash tests/run_unit.sh "${test_files[@]}" \
    "${pytest_args[@]}"
