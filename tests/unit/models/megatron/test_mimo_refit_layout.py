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

import pytest

from nemo_rl.models.megatron.mimo import merge_mimo_refit_param_info


def test_merge_orders_modules_by_their_first_rank_and_skips_silent_ranks():
    """Rank 0's module leads, so its weights open the agreed refit stream."""
    language = {"lm.embed": "a", "lm.norm": "b"}
    images = {"vision.patch": "c"}

    layout = merge_mimo_refit_param_info(
        [("language", language), None, ("language", language), ("images", images)]
    )

    assert list(layout.param_info) == ["lm.embed", "lm.norm", "vision.patch"]
    assert layout.module_params == {
        "language": ["lm.embed", "lm.norm"],
        "images": ["vision.patch"],
    }
    assert layout.module_owner == {"language": 0, "images": 3}


def test_merge_takes_each_module_from_its_first_report():
    layout = merge_mimo_refit_param_info(
        [
            ("images", {"vision.patch": "a"}),
            ("language", {"lm.embed": "b"}),
            ("images", {"vision.other": "c"}),
        ]
    )

    assert layout.module_params == {
        "images": ["vision.patch"],
        "language": ["lm.embed"],
    }
    assert layout.module_owner == {"images": 0, "language": 1}


def test_merge_rejects_a_parameter_two_modules_export():
    with pytest.raises(RuntimeError, match="already claimed"):
        merge_mimo_refit_param_info(
            [("language", {"shared": "a"}), ("images", {"shared": "a"})]
        )
