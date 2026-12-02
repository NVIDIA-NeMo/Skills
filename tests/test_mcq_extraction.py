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

import json

import pytest

from nemo_skills.evaluation.evaluator.mcq import eval_mcq


def _predicted(tmp_path, generation):
    path = tmp_path / "output.jsonl"
    path.write_text(json.dumps({"generation": generation, "expected_answer": "C"}) + "\n")
    eval_mcq({"input_file": str(path)})
    return json.loads(path.read_text())["predicted_answer"]


@pytest.mark.parametrize(
    "generation",
    [
        "Reasoning.\nAnswer: C",
        "Reasoning.\n**Answer: C**",
        "Reasoning.\n**Answer:** C",
        "Reasoning.\nAnswer: **C**",
        "Reasoning.\nAnswer: (C)",
        "Reasoning.\nAnswer: `C`",
        "Reasoning.\nAnswer: [C]",
    ],
)
def test_answer_line_letter_with_markup(tmp_path, generation):
    assert _predicted(tmp_path, generation) == "C"


def test_withdrawn_answer_is_not_scored(tmp_path):
    generation = "First pass.\nAnswer: C\nThat was wrong.\nAnswer: **A**"
    assert _predicted(tmp_path, generation) == "A"


def test_any_amount_of_whitespace_before_the_letter(tmp_path):
    assert _predicted(tmp_path, "First pass.\nAnswer: A\nThat was wrong.\nAnswer:     C") == "C"


def test_words_after_answer_are_not_letters(tmp_path):
    assert _predicted(tmp_path, "Reasoning.\nAnswer: Cannot be determined") is None


@pytest.mark.parametrize(
    "generation",
    [
        "Reasoning.\nAnswer: (A common misconception is that C is correct.)",
        "Reasoning.\nAnswer: [A list of reasons follows]",
        "Reasoning.\nAnswer: (C)annot be determined",
    ],
)
def test_opened_delimiter_must_close_around_the_letter(tmp_path, generation):
    assert _predicted(tmp_path, generation) is None


def test_bold_around_a_parenthesized_letter(tmp_path):
    assert _predicted(tmp_path, "Reasoning.\nAnswer: **(C)**") == "C"
