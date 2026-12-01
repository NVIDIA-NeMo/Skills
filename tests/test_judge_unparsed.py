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

from nemo_skills.evaluation.metrics.math_metrics import MathMetrics
from nemo_skills.evaluation.metrics.physics_metrics import PhysicsMetrics


def _prediction(judgement, answer_key="predicted_answer"):
    return {answer_key: "42", "judgement": judgement}


def test_unparsed_judgements_are_counted_and_still_scored_wrong():
    metrics = MathMetrics()
    metrics.update([_prediction("Judgement: Yes"), _prediction("The response looks fine to me.")])
    metrics.update([_prediction("Judgement: No"), _prediction("Judgement: Yes")])

    results = metrics.get_metrics()
    # One of the four judge replies has no readable verdict.
    assert results["pass@1[avg-of-2]"]["judge_unparsed"] == 1
    assert results["pass@2"]["judge_unparsed"] == 1
    # It still counts as wrong, as before: (1 + 0) / 2 and (0 + 1) / 2, averaged over two problems.
    assert results["pass@1[avg-of-2]"]["judge_correct"] == pytest.approx(50.0)
    assert metrics.metrics_to_print()["judge_unparsed"] is not None


def test_no_unparsed_key_when_every_judgement_is_readable():
    metrics = MathMetrics()
    metrics.update([_prediction("Judgement: Yes")])
    assert "judge_unparsed" not in metrics.get_metrics()["pass@1"]


def test_physics_metrics_count_unreadable_judgements():
    metrics = PhysicsMetrics()
    metrics.update([_prediction("[Correct]", "generation"), _prediction("I cannot tell.", "generation")])
    assert metrics.get_metrics()["pass@2"]["judge_unparsed"] == 1

    metrics.reset()
    metrics.update([_prediction("[Correct]", "generation")])
    assert "judge_unparsed" not in metrics.get_metrics()["pass@1"]
