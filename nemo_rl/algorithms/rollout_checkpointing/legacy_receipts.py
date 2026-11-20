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

"""Lossless receipt adaptation for the proven legacy schema-5 forest writer."""

from copy import deepcopy
from typing import Any


def normalize_legacy_schema5_receipts(ledger_state: dict[str, Any]) -> dict[str, Any]:
    """Remove only a retired, exactly empty acknowledgement list from a copy.

    The caller must first prove the old forest row format and unchanged consumer.
    Nonempty acknowledgements are custody state and cannot be discarded. Current
    SDK validation still rejects every other incompatible field or value.
    """
    # Gym is optional outside token-captured forest recovery.
    from nemo_gym.models.token_capture.staging.records import RolloutReceipt

    if (
        type(ledger_state.get("schema_version")) is not int
        or ledger_state["schema_version"] != 5
    ):
        raise ValueError("Only the proven legacy schema-5 forest writer is supported")
    result = deepcopy(ledger_state)
    for group in result["groups"]:
        for sibling in group["siblings"]:
            for attempt in sibling["attempts"]:
                receipt = attempt.get("receipt")
                if receipt is None:
                    continue
                if (
                    isinstance(receipt, dict)
                    and "quiescent_unserved_call_ids" in receipt
                ):
                    acknowledgements = receipt["quiescent_unserved_call_ids"]
                    if type(acknowledgements) is not list or acknowledgements:
                        raise ValueError(
                            "Legacy receipt has unresolved acknowledgement state"
                        )
                    del receipt["quiescent_unserved_call_ids"]
                RolloutReceipt.model_validate(receipt)
    return result
