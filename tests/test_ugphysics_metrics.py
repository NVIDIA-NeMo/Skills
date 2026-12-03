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

from nemo_skills.evaluation.metrics.ugphysics_metrics import UGPhysicsMetrics


@pytest.mark.parametrize(
    "judgement, expected",
    [
        # the format the judge prompt asks for
        ("## Equivalence Judgement\nTRUE\n\n## Justification\nSame value.", True),
        ("## Equivalence Judgement\nFALSE\n\n## Justification\nDifferent units.", False),
        # other header styles, with prose in the justification that must not decide
        ("#Equivalence Judgement\nFALSE\n\n#Justification\nThe ratio is true only when R = 2.", False),
        ("**Equivalence Judgement**: FALSE\n\nThis would be true for an ideal gas only.", False),
        ("### Equivalence Judgment\n**TRUE**\n\nA false sign convention is not involved.", True),
        ("Equivalence Judgement: TRUE\nIt is false to say the units differ.", True),
        ("__Equivalence Judgement__: TRUE\n\nSame value in other units.", True),
        # the header phrase quoted inside the justification is not a section
        (
            '## Equivalence Judgement\nFALSE\n\n## Justification\nThe phrase "Equivalence Judgement: TRUE" would be incorrect.',
            False,
        ),
        # the header words split across lines in the justification are not a section
        ("Equivalence Judgement: FALSE\n\nJustification:\nEquivalence\nJudgement: TRUE would be incorrect.", False),
        # closing emphasis after the verdict, and CRLF line endings
        ("__Equivalence Judgement__: __TRUE__\n\nSame value.", True),
        ("Equivalence Judgement: TRUEish\n\nFALSE", False),
        ("Equivalence Judgement: TRUE\r\nEquivalence Judgement:\r\nFALSE\r\n", False),
        # closing hashes on a Markdown header
        ("## Equivalence Judgement\nTRUE\n\n## Equivalence Judgement ##\nFALSE", False),
        # a revised verdict: the last one wins
        ("## Equivalence Judgement\nTRUE\n\nOn reflection:\n## Equivalence Judgement\nFALSE", False),
        # no header: a verdict alone on its line still counts, prose does not
        ("The answers match.\n\nTRUE", True),
        ("The answers match.\n\n**FALSE**", False),
        ("It is false that the answers differ, so they match.", None),
        ("", None),
    ],
)
def test_is_correct_judgement(judgement, expected):
    metrics = UGPhysicsMetrics()
    assert metrics.is_correct_judgement(judgement, return_none=True) is expected
    assert metrics.is_correct_judgement(judgement) is bool(expected)
