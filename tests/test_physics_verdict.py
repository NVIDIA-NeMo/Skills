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

from nemo_skills.evaluation.metrics.physics_metrics import PhysicsMetrics


@pytest.mark.parametrize(
    "judgement,expected",
    [
        ("The answer matches. [Correct]", True),
        ("The answer does not match. [Incorrect]", False),
        # The judge names both while reasoning; its final token is the verdict.
        ("An answer of 3 J would be [Correct], but the response gives 3 kJ. [Incorrect]", False),
        ("At first glance [Incorrect], but the units convert exactly. [Correct]", True),
        ("[CORRECT]", True),
        ("no verdict here", False),
        ("", False),
    ],
)
def test_physics_judgement_uses_last_verdict(judgement, expected):
    assert PhysicsMetrics().is_correct_judgement(judgement) is expected


@pytest.mark.parametrize("judgement", ["no verdict here", "", None])
def test_physics_judgement_unreadable_is_none_on_request(judgement):
    assert PhysicsMetrics().is_correct_judgement(judgement, return_none=True) is None
