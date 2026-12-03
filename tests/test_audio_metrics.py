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

from nemo_skills.evaluation.metrics.audio_metrics import AudioMetrics


@pytest.mark.parametrize(
    "judgement,expected",
    [
        ("Explanation: matches the reference.\nRating: 4", (True, 4.0)),
        ("Explanation: close.\nRating: 4/5", (True, 4.0)),
        ("Explanation: close.\nRating: **3**", (True, 3.0)),
        ("Judgement: Yes", (True, 5.0)),
        ("Judgement: [Yes]", (True, 5.0)),
        # the judge's last verdict decides
        ("A first pass gave Rating: 5, but the dates differ.\nRating: 1", (False, 1.0)),
        ("Judgement: Yes. On reflection the names differ.\nJudgement: No", (False, 0.0)),
        ("Rating: 5\nOn reflection the dates differ.\nJudgement: No", (False, 0.0)),
        ("Judgement: No\nOn reflection it matches.\nRating: 4", (True, 4.0)),
        # a rating outside the 0-5 scale is not an AudioBench rating
        ("Explanation: mostly right.\nRating: 8/10", (False, 0.0)),
        ("Explanation: mostly right.\nRating: 7", (False, 0.0)),
        ("Explanation: mostly right.\nRating: **4**/10", (False, 0.0)),
        ("Explanation: mostly right.\nRating: 4/**10**", (False, 0.0)),
        ("Explanation: mostly right.\nRating: 4/-10", (False, 0.0)),
        ("Explanation: mostly right.\nRating: 4/ten", (False, 0.0)),
        ("Explanation: close.\nRating: 4 / 5", (True, 4.0)),
        ("Explanation: mostly right.\nRating: 4/5e1", (False, 0.0)),
        ("Explanation: close.\nRating: 4/5.", (True, 4.0)),
        ("Rating: 5\nOn reflection it is wrong.\nRating: -1", (False, 0.0)),
        ("Explanation: close.\nRating: __4__", (True, 4.0)),
        # an unlabelled yes is not a verdict
        ("The model says yes where the reference says no.", (False, 0.0)),
    ],
)
def test_extract_judge_result(judgement, expected):
    assert AudioMetrics()._extract_judge_result(judgement) == expected
