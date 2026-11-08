# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Exercise DSA metric collection against the pinned Megatron logging helper."""

from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest

if TYPE_CHECKING:
    from megatron.core.process_groups_config import ProcessGroupCollection

pytestmark = pytest.mark.mcore


@pytest.fixture
def model_config() -> SimpleNamespace:
    return SimpleNamespace(
        experimental_attention_variant="dsa",
        dsa_indexer_loss_coeff=0.1,
        dsa_min_memory_backend="cute",
        num_layers=8,
        hybrid_layer_pattern="M*M*M*M*",
    )


@pytest.fixture
def language_groups() -> "ProcessGroupCollection":
    # Process groups belong to the optional Megatron backend.
    import torch
    from megatron.core.process_groups_config import ProcessGroupCollection

    cp = Mock(spec=torch.distributed.ProcessGroup)
    cp.size.return_value = 64
    return ProcessGroupCollection(
        pp=Mock(spec=torch.distributed.ProcessGroup),
        cp=cp,
        dp_gtp_remat=Mock(spec=torch.distributed.ProcessGroup),
    )


@pytest.fixture
def mpu_groups(
    monkeypatch: pytest.MonkeyPatch, language_groups: "ProcessGroupCollection"
) -> Mock:
    # The actual reducer resolves MPU groups for non-MIMO reference callers.
    from megatron.core.process_groups_config import ProcessGroupCollection

    factory = Mock(return_value=language_groups)
    monkeypatch.setattr(ProcessGroupCollection, "use_mpu_process_groups", factory)
    return factory


@pytest.fixture
def collectives(monkeypatch: pytest.MonkeyPatch) -> Mock:
    # Keep the real helper, reduction selection, normalization, and tracker reset.
    import torch
    from megatron.core.transformer.experimental_attention_variant.dsa import (
        DSAIndexerLossLoggingHelper,
    )

    monkeypatch.setattr(
        DSAIndexerLossLoggingHelper,
        "tracker",
        {"values": torch.tensor([2.0, 0.0, 2.0, 0.0, 2.0, 0.0, 2.0, 0.0])},
    )
    all_reduce = Mock()
    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    return all_reduce


@pytest.mark.parametrize("use_mpu", [False, True])
def test_cute_uses_language_groups_hybrid_divisor_and_microbatch_scale(
    model_config: SimpleNamespace,
    language_groups: "ProcessGroupCollection",
    mpu_groups: Mock,
    collectives: Mock,
    use_mpu: bool,
) -> None:
    # Import the real collector and optional logging helper as the MTP tests do.
    from megatron.core.transformer.experimental_attention_variant.dsa import (
        DSAIndexerLossLoggingHelper,
    )

    from nemo_rl.models.megatron.common import get_dsa_indexer_metrics

    metrics = get_dsa_indexer_metrics(
        model_config,
        loss_scale=0.125,
        pg_collection=None if use_mpu else language_groups,
    )
    assert metrics == pytest.approx({"indexer_loss": 0.25, "indexer_raw_loss": 2.5})
    assert [call.kwargs["group"] for call in collectives.call_args_list] == [
        language_groups.pp,
        language_groups.cp,
        language_groups.dp_gtp_remat,
    ]
    assert not DSAIndexerLossLoggingHelper.tracker["values"].any()
    if use_mpu:
        mpu_groups.assert_called_once_with(required_pgs=["pp", "cp", "dp_gtp_remat"])
    else:
        mpu_groups.assert_not_called()


@pytest.mark.parametrize("use_mpu", [False, True])
def test_active_reference_uses_pinned_reducer_and_mpu_fallback(
    model_config: SimpleNamespace,
    language_groups: "ProcessGroupCollection",
    mpu_groups: Mock,
    collectives: Mock,
    use_mpu: bool,
) -> None:
    # Optional backend imports stay inside the mcore test.
    from megatron.core.transformer.experimental_attention_variant.dsa import (
        DSAIndexerLossLoggingHelper,
    )

    from nemo_rl.models.megatron.common import get_dsa_indexer_metrics

    model_config.dsa_min_memory_backend = "reference"
    metrics = get_dsa_indexer_metrics(
        model_config,
        loss_scale=0.5,
        pg_collection=None if use_mpu else language_groups,
    )
    assert metrics == pytest.approx({"indexer_loss": 0.5})
    assert [call.kwargs["group"] for call in collectives.call_args_list] == [
        language_groups.pp,
        language_groups.dp_gtp_remat,
    ]
    assert not DSAIndexerLossLoggingHelper.tracker["values"].any()
    if use_mpu:
        mpu_groups.assert_called_once_with(required_pgs=["pp", "dp_gtp_remat"])
    else:
        mpu_groups.assert_not_called()


@pytest.mark.parametrize(
    ("variant", "backend", "loss_coeff"),
    [
        (None, "cute", 0.1),
        ("dsa", "cute", None),
        ("dsa", "reference", None),
        ("dsa", "reference", 0.0),
        ("dsa", "reference", -0.1),
    ],
)
def test_non_dsa_and_disabled_loss_skip_collection(
    model_config: SimpleNamespace,
    mpu_groups: Mock,
    collectives: Mock,
    variant: str | None,
    backend: str,
    loss_coeff: float | None,
) -> None:
    # common imports optional Megatron dependencies.
    from nemo_rl.models.megatron.common import get_dsa_indexer_metrics

    model_config.experimental_attention_variant = variant
    model_config.dsa_min_memory_backend = backend
    model_config.dsa_indexer_loss_coeff = loss_coeff
    assert get_dsa_indexer_metrics(model_config) == {}
    mpu_groups.assert_not_called()
    collectives.assert_not_called()


def test_cute_zero_coefficient_collects_without_single_rank_cp_reduction(
    model_config: SimpleNamespace,
    language_groups: "ProcessGroupCollection",
    collectives: Mock,
) -> None:
    # common imports optional Megatron dependencies.
    from nemo_rl.models.megatron.common import get_dsa_indexer_metrics

    model_config.dsa_indexer_loss_coeff = 0.0
    language_groups.cp.size.return_value = 1
    assert get_dsa_indexer_metrics(
        model_config, pg_collection=language_groups
    ) == pytest.approx({"indexer_loss": 2.0, "indexer_raw_loss": 2.0})
    assert [call.kwargs["group"] for call in collectives.call_args_list] == [
        language_groups.pp,
        language_groups.dp_gtp_remat,
    ]


def test_cute_requires_language_cp_group(
    model_config: SimpleNamespace,
    language_groups: "ProcessGroupCollection",
    collectives: Mock,
) -> None:
    # common imports optional Megatron dependencies.
    from nemo_rl.models.megatron.common import get_dsa_indexer_metrics

    language_groups.cp = None
    with pytest.raises(ValueError, match="language CP"):
        get_dsa_indexer_metrics(model_config, pg_collection=language_groups)
    collectives.assert_not_called()
