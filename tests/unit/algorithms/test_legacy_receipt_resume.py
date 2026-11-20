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

"""The legacy reader must preserve custody and fail closed on every other shape."""

from copy import deepcopy
from typing import Any

import pytest
from pydantic import ValidationError

from nemo_rl.algorithms.rollout_checkpointing.legacy_receipts import (
    normalize_legacy_schema5_receipts,
)


def state_for(receipt: dict[str, Any] | None) -> dict[str, Any]:
    return {
        "schema_version": 5,
        "groups": [
            {
                "siblings": [
                    {
                        "attempts": [
                            {"receipt": receipt, "status": "sealed"},
                            {"receipt": None},
                        ]
                    }
                ]
            }
        ],
    }


def receipt(**extra: Any) -> dict[str, Any]:
    return {
        "capture_key": "synthetic",
        "capture_poisoned": True,
        "failure_reason": "synthetic",
        **extra,
    }


def test_remove_only_exact_empty_field_without_changing_original() -> None:
    original = state_for(receipt(quiescent_unserved_call_ids=[]))
    before = deepcopy(original)
    actual = normalize_legacy_schema5_receipts(original)
    expected = state_for(receipt())
    assert actual == expected
    assert original == before
    assert normalize_legacy_schema5_receipts(actual) == expected


@pytest.mark.parametrize("value", [["unacknowledged-call"], None, (), {}, False])
def test_acknowledgement_custody_is_never_dropped(value: Any) -> None:
    state = state_for(receipt(quiescent_unserved_call_ids=value))
    before = deepcopy(state)
    with pytest.raises(ValueError, match="acknowledgement state"):
        normalize_legacy_schema5_receipts(state)
    assert state == before


@pytest.mark.parametrize("version", [4, 6, True])
def test_other_schemas_are_not_legacy_forest(version: Any) -> None:
    state = state_for(receipt())
    state["schema_version"] = version
    with pytest.raises(ValueError, match="schema-5"):
        normalize_legacy_schema5_receipts(state)


def test_native_sdk_rejects_unrelated_extra_field_after_empty_field_removed() -> None:
    state = state_for(receipt(quiescent_unserved_call_ids=[], unknown_extra=True))
    with pytest.raises(ValidationError):
        normalize_legacy_schema5_receipts(state)


def test_every_sibling_and_attempt_is_checked() -> None:
    good = state_for(receipt(quiescent_unserved_call_ids=[]))
    bad = state_for(receipt(quiescent_unserved_call_ids=["pending"]))
    good["groups"].extend(bad["groups"])
    with pytest.raises(ValueError, match="acknowledgement state"):
        normalize_legacy_schema5_receipts(good)
