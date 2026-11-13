"""CPU regressions for the current upstream NT4 mapping and native parser."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.mcore
ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def replay_module(monkeypatch):
    from megatron.core.transformer.moe.router_replay import RouterReplay

    from nemo_rl.models.megatron import router_replay

    monkeypatch.setattr(router_replay, "_is_nemotron4_provider", lambda cfg: cfg.nt4)
    RouterReplay.clear_global_router_replay_instances()
    yield router_replay
    RouterReplay.clear_global_router_replay_instances()


def _config(pattern="M-*EME", nt4=True):
    return SimpleNamespace(
        num_layers=len(pattern),
        hybrid_layer_pattern=pattern,
        moe_router_topk=2,
        num_moe_experts=512,
        nt4=nt4,
        sequence_parallel=False,
    )


def test_upstream_mapping_keeps_compact_physical_and_grouped_layouts(replay_module):
    layout = replay_module.router_replay_layout(_config())
    assert layout.moe_layer_numbers == (4, 6)
    assert layout.moe_column_indices(2) == (0, 1)
    assert layout.moe_column_indices(6) == (3, 5)
    assert layout.moe_column_indices(4) == (2, 3)
    assert layout.moe_column_indices(3) is None


def test_upstream_native_parser_excludes_pipeline_separators_and_mtp(replay_module):
    config = _config()
    config.hybrid_layer_pattern = "M-|*EME/*E/*E"
    assert replay_module.router_replay_layout(config).moe_column_indices(4) == (2, 3)


@pytest.mark.parametrize("pattern", ["ME?E", "ME*E/*E/ME"])
def test_upstream_native_parser_rejects_invalid_patterns(replay_module, pattern):
    config = _config()
    config.hybrid_layer_pattern = pattern
    with pytest.raises(ValueError):
        replay_module.router_replay_layout(config)


def test_non_nt4_hybrids_keep_their_existing_payload_layouts(replay_module):
    layout = replay_module.router_replay_layout(_config(nt4=False))
    assert layout.moe_column_indices(4) is None
    assert layout.moe_column_indices(2) == (0, 1)


def test_upstream_nano_fixture_keeps_all_28_moe_routes(replay_module):
    fixture = ROOT / "tests/unit/models/megatron/fixtures/nemotron4_nano/config.json"
    text = json.loads(fixture.read_text())["text_config"]
    symbols = {
        "linear_attention": "M",
        "mlp": "-",
        "full_attention": "*",
        "shortcut_moe_attn": "*E",
        "shortcut_moe_gdp": "ME",
    }
    pattern = "".join(symbols[t] for t in text["layer_types"])
    config = _config(pattern)
    config.hybrid_layer_pattern += "/*E" * text["num_nextn_predict_layers"]
    expected = tuple(
        i for i, t in enumerate(text["layer_types"]) if t.startswith("shortcut_moe_")
    )
    layout = replay_module.router_replay_layout(config)
    assert len(expected) == 28
    assert len(text["layer_types"]) == 44
    assert layout.total_num_layers == 72
    assert layout.moe_column_indices(44) == expected
    assert layout.moe_column_indices(28) == tuple(range(28))


@pytest.mark.parametrize("width, columns", [(2, (0, 1)), (4, (2, 3)), (6, (3, 5))])
def test_real_router_assignments_use_model_layer_numbers(
    replay_module, monkeypatch, width, columns
):
    monkeypatch.setenv("NRL_ROUTER_REPLAY_VALIDATE", "1")
    from megatron.core.transformer.moe.router_replay import RouterReplay

    model = torch.nn.Module()
    model.config = _config()
    for layer in (6, 4):
        router = torch.nn.Module()
        router.layer_number = layer
        router.router_replay = RouterReplay()
        model.add_module(f"router_{layer}", router)
    routes = torch.arange(3 * width * 2, dtype=torch.int16).reshape(3, width, 2)
    routes[-1] = -1
    assignments = replay_module.build_router_replay_assignments(model, routes)
    assert len(assignments) == 2
    assert torch.equal(assignments[0][1], routes[:, columns[1]].long())
    assert torch.equal(assignments[1][1], routes[:, columns[0]].long())
