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

import logging
import re

from nemo_skills.evaluation.metrics.math_metrics import MathMetrics
from nemo_skills.utils import get_logger_name

LOG = logging.getLogger(get_logger_name(__file__))


class UGPhysicsMetrics(MathMetrics):
    def __init__(self, compute_no_answer: bool = False, answer_key: str = "generation"):
        super().__init__(compute_no_answer=compute_no_answer)
        self.answer_key = answer_key

    def is_correct_judgement(self, judgement: str, return_none: bool = False) -> bool:
        """Parse UGPhysics judgement that returns TRUE or FALSE in ## Equivalence Judgement section.

        The section header is read in any markdown style ("## ...", "#...", "**...**", "...:"),
        with the verdict on the same line or the next one, and the last such verdict wins.
        Without a header, only a TRUE or FALSE standing on a line of its own counts, so a
        "true" or "false" in the justification's prose is not read as the verdict.
        """
        if judgement:
            # The Equivalence Judgement header must start its line and keep both words on it, so the
            # phrase quoted inside the justification is not read as a section; the verdict sits on the
            # same line or the next (LF or CRLF), and may close with emphasis such as "__TRUE__"
            equiv_matches = re.findall(
                r"^[ \t#*_>]*Equivalence[ \t]*Judge?ment[ \t*_:\]#]*(?:\r?\n[ \t*_\[(]*)?(TRUE|FALSE)(?![A-Za-z0-9])",
                judgement,
                re.IGNORECASE | re.MULTILINE,
            )
            if equiv_matches:
                return equiv_matches[-1].upper() == "TRUE"
            # Fallback: a TRUE or FALSE alone on its line (optionally bold or bracketed), use last match
            line_matches = re.findall(r"^[\s*_\[(]*(TRUE|FALSE)[\s*_\])\.]*$", judgement, re.IGNORECASE | re.MULTILINE)
            if line_matches:
                return line_matches[-1].upper() == "TRUE"

        # improper judgement format, so have to judge as false
        return None if return_none else False

    def get_incorrect_sample(self, prediction: dict) -> dict:
        prediction = prediction.copy()
        if "symbolic_correct" in prediction:
            prediction["symbolic_correct"] = False
        if "judgement" in prediction:
            prediction["judgement"] = "FALSE"
        prediction[self.answer_key] = None
        return prediction
