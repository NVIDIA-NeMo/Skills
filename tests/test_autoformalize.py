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

from types import SimpleNamespace

import pytest

from nemo_skills.inference.autoformalize import AutoformalizeTask


class CompilingSandbox:
    async def execute_code(self, code, **kwargs):  # noqa: ARG002
        return {"process_status": "completed", "stdout": ""}, None


def build_task(judge_reply, exact_match):
    task = object.__new__(AutoformalizeTask)
    task.cfg = SimpleNamespace(judge_enabled=True, judge_exact_match=exact_match)
    task.sandbox = CompilingSandbox()

    async def backtranslate(code):  # noqa: ARG001
        return "Show that n^2 >= n for every natural number n."

    async def judge(backtranslation, data_point):  # noqa: ARG001
        return judge_reply

    task._backtranslate_code = backtranslate
    task._judge_backtranslation = judge
    return task


async def judged(judge_reply, exact_match):
    task = build_task(judge_reply, exact_match)
    result = await AutoformalizeTask._judge_code(task, "theorem t : True := trivial", {"problem": "p"})
    return result["passed_compile_judge"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply",
    [
        "True",
        "**True**",
        "True.",
        "<think>The domains match and so does the claim.</think>\nTrue",
        "The domains match and so does the claim.</think>\n\nTrue",
    ],
)
async def test_lenient_mode_accepts_a_true_verdict(reply):
    assert await judged(reply, exact_match=False)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply",
    [
        "They differ: the original is only true for n > 1, the formalization claims it for every n.",
        "Not the same problem. The formalized statement is untrue for x = 0.",
        "<think>Is it true for n = 0?</think>\nThey differ in the domain of n.",
        "False",
        "",
    ],
)
async def test_lenient_mode_rejects_an_explanation_that_mentions_true(reply):
    assert not await judged(reply, exact_match=False)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply, expected", [("True", True), (" true \n", True), ("**True**", False), ("False", False)]
)
async def test_exact_mode_is_unchanged(reply, expected):
    assert await judged(reply, exact_match=True) is expected
