"""CPU regressions for shared logical route projection and receipt integrity."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import pytest
import torch

pytest.importorskip("nemo_gym.token_id_capture.staging")

from nemo_gym.token_id_capture.staging.digest import compute_extras_digest  # noqa: E402

from nemo_rl.data_plane.schema import ROUTE_ENCODING_ENVELOPE, ROUTE_ENCODING_LIST
from nemo_rl.experience.route_assembly import (
    ROUTE_FAILURE_INTEGRITY,
    ROUTE_FAILURE_MODEL_SHAPE,
    ROUTE_FAILURE_PREFIX_BOUNDARY,
    RouteFragment,
    RouteLayout,
    execute_route_plan,
)
from nemo_rl.experience.route_plan import (
    ROUTE_PLAN_SCHEMA_VERSION,
    RouteAssemblyPlan,
    RouteSpan,
)
from nemo_rl.utils.routed_experts_codec import encode_routed_experts

pytestmark = pytest.mark.nemo_gym


def _layout() -> RouteLayout:
    # A generic supplied layout; shortcut grouping is tested independently.
    return RouteLayout(
        moe_layer_numbers=(2, 4, 7),
        total_num_layers=7,
        top_k=2,
        extra_payload_columns={5: (0, 1, 4)},
    )


def _routes(rows: int, width: int, *, start: int = 0) -> torch.Tensor:
    return torch.arange(start, start + rows * width * 2, dtype=torch.int16).reshape(
        rows, width, 2
    )


def _contribution(
    key: str,
    routes: torch.Tensor,
    *,
    carry: int,
    generation: int,
    boundary_rows: int = 0,
    metadata: dict[str, Any] | None = None,
    encoding: int = ROUTE_ENCODING_ENVELOPE,
) -> tuple[RouteSpan, RouteFragment]:
    extras = dict(metadata or {})
    extras["routed_experts"] = (
        encode_routed_experts(routes)
        if encoding == ROUTE_ENCODING_ENVELOPE
        else routes.tolist()
    )
    return (
        RouteSpan(
            staging_key=key,
            carry_len=carry,
            generation_len=generation,
            staged_route_len=len(routes),
            extras_digest_version=1,
            extras_digest=compute_extras_digest(extras),
            boundary_rows=boundary_rows,
        ),
        RouteFragment(
            routes,
            encoding,
            json.dumps(metadata or {}, separators=(",", ":")).encode(),
        ),
    )


def _execute(
    contributions: list[tuple[RouteSpan, RouteFragment]],
    *,
    layout: RouteLayout,
) -> tuple[torch.Tensor | None, str | None]:
    spans, fragments = zip(*contributions)
    length = sum(span.carry_len + span.generation_len for span in spans)
    plan = RouteAssemblyPlan(
        ROUTE_PLAN_SCHEMA_VERSION,
        "staging",
        tuple(spans),
        tuple(span.staging_key for span in spans),
        length,
    )
    return execute_route_plan(
        plan,
        dict(zip((span.staging_key for span in spans), fragments)),
        layout=layout,
        canonical_len=length,
    )


def test_existing_compact_and_physical_layouts_keep_their_indices() -> None:
    layout = RouteLayout((2, 4, 7), total_num_layers=7, top_k=2)
    assert layout.moe_column_indices(3) == (0, 1, 2)
    assert layout.moe_column_indices(7) == (1, 3, 6)
    assert layout.moe_column_indices(5) is None
    assert RouteLayout.compressed(num_moe_layers=3, top_k=2).dims == (3, 2)


def test_logical_layout_maps_columns_and_preserves_missing_route_sentinel() -> None:
    layout = _layout()
    routes = _routes(3, 5)
    routes[-1] = -1
    projected = layout.select_moe_columns(routes)
    assert layout.dims == (3, 2)
    assert layout.moe_column_indices(5) == (0, 1, 4)
    assert torch.equal(projected, routes[:, [0, 1, 4], :])
    assert bool(projected[-1].eq(-1).all())
    assert layout.select_moe_columns(torch.zeros(1, 5, 3)) is None


@pytest.mark.parametrize("width", [3, 5, 7])
@pytest.mark.parametrize("encoding", [ROUTE_ENCODING_ENVELOPE, ROUTE_ENCODING_LIST])
def test_executor_accepts_all_layouts_with_real_receipt_digest(
    width: int, encoding: int
) -> None:
    layout = _layout()
    routes = _routes(3, width)
    routes[-1] = -1
    routed, reason = _execute(
        [_contribution("a", routes, carry=1, generation=2, encoding=encoding)],
        layout=layout,
    )
    expected_columns = {3: [0, 1, 2], 5: [0, 1, 4], 7: [1, 3, 6]}[width]
    assert reason is None
    assert torch.equal(routed, routes[:, expected_columns, :])


def test_executor_full_tail_and_sentinel_spans_keep_exact_token_positions() -> None:
    first = _routes(3, 5)
    tail = _routes(1, 5, start=100)
    missing = _routes(0, 5)
    routed, reason = _execute(
        [
            _contribution("a", first, carry=1, generation=2),
            _contribution("b", tail, carry=2, generation=1),
            _contribution("c", missing, carry=1, generation=1),
        ],
        layout=_layout(),
    )
    expected = torch.full((8, 3, 2), -1, dtype=torch.int16)
    expected[:3] = first[:, [0, 1, 4], :]
    expected[5] = tail[0, [0, 1, 4], :]
    assert reason is None
    assert torch.equal(routed, expected)


def test_executor_repairs_boundary_row_after_logical_projection() -> None:
    first = _routes(3, 5)
    first[-1] = -1
    second = _routes(3, 5, start=100)
    second[-1] = -1
    routed, reason = _execute(
        [
            _contribution("a", first, carry=1, generation=2),
            _contribution("b", second, carry=1, generation=1, boundary_rows=1),
        ],
        layout=_layout(),
    )
    expected = torch.cat((first[:2], second))[:, [0, 1, 4], :]
    assert reason is None
    assert torch.equal(routed, expected)


@pytest.mark.parametrize("boundary_width", [3, 5, 7])
def test_executor_projects_legacy_prefix_boundary_columns(boundary_width: int) -> None:
    first = _routes(2, 5)
    boundary = _routes(1, boundary_width, start=100)
    second = _routes(1, 5, start=200)
    routed, reason = _execute(
        [
            _contribution("a", first, carry=1, generation=1),
            _contribution(
                "b",
                second,
                carry=0,
                generation=1,
                metadata={
                    "routed_experts_prefix_boundary": encode_routed_experts(boundary)
                },
            ),
        ],
        layout=_layout(),
    )
    columns = {3: [0, 1, 2], 5: [0, 1, 4], 7: [1, 3, 6]}[boundary_width]
    expected = torch.cat(
        (first[:1, [0, 1, 4]], boundary[:, columns], second[:, [0, 1, 4]])
    )
    assert reason is None
    assert torch.equal(routed, expected)


@pytest.mark.parametrize("boundary", [[[1, 2]], [[[[1, 2]]]], [[[1, 2]]] * 2])
def test_executor_rejects_bad_legacy_boundary_rank_or_row_count(boundary: Any) -> None:
    routed, reason = _execute(
        [
            _contribution("a", _routes(2, 5), carry=1, generation=1),
            _contribution(
                "b",
                _routes(1, 5),
                carry=0,
                generation=1,
                metadata={"routed_experts_prefix_boundary": boundary},
            ),
        ],
        layout=_layout(),
    )
    assert routed is None
    assert reason == ROUTE_FAILURE_PREFIX_BOUNDARY


def test_executor_verifies_raw_payload_before_projecting_unselected_columns() -> None:
    span, fragment = _contribution("a", _routes(2, 5), carry=1, generation=1)
    corrupt = fragment.routes.clone()
    corrupt[:, 2] += 1  # This logical column is dropped from the replay tensor.
    routed, reason = _execute(
        [(span, replace(fragment, routes=corrupt))], layout=_layout()
    )
    assert routed is None
    assert reason == ROUTE_FAILURE_INTEGRITY


def test_executor_rejects_unsupported_payload_width() -> None:
    routed, reason = _execute(
        [_contribution("a", _routes(2, 4), carry=1, generation=1)], layout=_layout()
    )
    assert routed is None
    assert reason == ROUTE_FAILURE_MODEL_SHAPE


def test_direct_raw_width_layout_stays_unchanged_until_trainer_projection() -> None:
    routes = _routes(2, 5)
    assembled, reason = _execute(
        [_contribution("a", routes, carry=1, generation=1)],
        layout=RouteLayout.compressed(num_moe_layers=5, top_k=2),
    )
    assert reason is None
    assert torch.equal(assembled, routes)
    assert torch.equal(_layout().select_moe_columns(assembled), routes[:, [0, 1, 4]])


def test_existing_physical_layout_takes_priority_when_widths_coincide() -> None:
    layout = RouteLayout(
        (2, 4),
        total_num_layers=4,
        top_k=2,
        extra_payload_columns={4: (0, 1)},
    )
    assert layout.moe_column_indices(4) == (1, 3)
