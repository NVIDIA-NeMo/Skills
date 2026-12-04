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

from nemo_skills.evaluation.evaluator.code import preprocess_code

CODE = "def add(a, b):\n    return a + b"


def _extract(generation, language="python"):
    return preprocess_code({"generation": generation}, language=language)["completion"]


@pytest.mark.parametrize(
    "generation",
    [
        f"```python\n{CODE}\n```",
        f"Here is the solution:\n```python\n{CODE}\n```\nThis adds two numbers.",
        f"Draft:\n```python\ndef add(a, b):\n    pass\n```\nFinal:\n```python\n{CODE}\n```\n",
        f"```python\n{CODE}\n```\nExample output:\n```\n3\n```\n",
        # fence tagged differently from the requested language
        f"```\n{CODE}\n```",
        f"Here is the solution:\n```\n{CODE}\n```\nThis adds two numbers.",
        f"```py\n{CODE}\n```\n",
        f"```Python\n{CODE}\n```\n",
        f"```python3\n{CODE}\n```\n",
        f"Draft:\n```\ndef add(a, b):\n    pass\n```\nFinal:\n```py\n{CODE}\n```\n",
        # reasoning trace
        f"<think>\nUse +.\n</think>\n\n```python\n{CODE}\n```",
        f"Use +.\n</think>\n\n```python\n{CODE}\n```",
        f"<think>\n```python\ndef add(a, b):\n    pass\n```\n</think>\n\n```python\n{CODE}\n```",
        # no fence at all
        CODE,
    ],
)
def test_preprocess_code_extracts_last_block(generation):
    assert _extract(generation) == CODE


def test_preprocess_code_generic_fence_cpp():
    code = "int main() { return 0; }"
    assert _extract(f"Solution:\n```c++\n{code}\n```\nDone.", language="cpp") == code
    assert _extract(f"Solution:\n```cpp\n{code}\n```\nDone.", language="cpp") == code


@pytest.mark.parametrize(
    "generation",
    [
        # truncated inside the final code block
        f"```python\n{CODE}",
        f"```\n{CODE}",
        f"Draft:\n```\ndef add(a, b):\n    pass\n```\nFinal:\n```\n{CODE}",
        # reasoning trace cut off before </think>: the code is only a draft
        "<think>\nLet me draft:\n```python\ndef add(a, b):\n    return a - b\n```\nhmm, wait",
        "<think>\nLet me draft:\n```python\ndef add(a, b):\n    return a - b\n```",
    ],
)
def test_preprocess_code_incomplete_generation_is_empty(generation):
    assert _extract(generation) == ""


def test_preprocess_code_keeps_content_whitespace_without_strip():
    # human-eval-infilling strips exactly one leading newline (the one ending the fence line)
    generation = '```python\n\n    return """\n"""\n```'
    completion = preprocess_code({"generation": generation}, strip_whitespace=False)["completion"]
    assert completion == '\n\n    return """\n"""\n'
    generation = '```py\n\n    return """\n"""\n```'
    completion = preprocess_code({"generation": generation}, strip_whitespace=False)["completion"]
    assert completion == '\n\n    return """\n"""\n'
