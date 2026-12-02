# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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
import logging
import re

from tqdm import tqdm

from nemo_skills.evaluation.evaluator.base import BaseEvaluatorConfig
from nemo_skills.evaluation.math_grader import extract_answer
from nemo_skills.utils import get_logger_name, nested_dataclass

LOG = logging.getLogger(get_logger_name(__file__))


def normalize_extracted_answer(extracted_answer: str) -> str:
    return (
        # In arabic these are the letters used for A-D in multiple choice questions
        extracted_answer.replace("أ", " A")
        .replace("ب", " B")
        .replace("ج", " C")
        .replace("د", " D")
        # In Bengali these are the letters used for A-D in multiple choice questions
        .replace("অ", " A")
        .replace("ব", " B")
        .replace("ড", " C")
        .replace("ঢ", " D")
        # In Japanese these are the letters sometimes used for A-D in multiple choice questions
        .replace("Ａ", " A")
        .replace("Ｂ", " B")
        .replace("Ｃ", " C")
        .replace("Ｄ", " D")
        .strip()
    )


@nested_dataclass(kw_only=True)
class MCQEvaluatorConfig(BaseEvaluatorConfig):
    extract_from_boxed: bool = True
    # only used if extract_from_boxed is False
    extract_regex: str | list[str] = r"The final answer is (.+)$"
    # if relaxed is True:
    #   extract from regex FIRST, if not found, extract from boxed
    # if relaxed is False:
    #   if extract_from_boxed is True -> extract from boxed{} ONLY
    #   else extract from regex ONLY
    relaxed: bool = True


def eval_mcq(cfg):
    eval_config = MCQEvaluatorConfig(**cfg)

    def extract_letter(
        text,
        extract_from_boxed: bool = True,
        extract_regex: str | list[str] = r"The final answer is (.+)$",
        relaxed=False,
    ):
        # extract prediction from boxed{} or regex
        extracted_answer = None
        if isinstance(extract_regex, list):
            for regex in extract_regex:
                extracted_answer = extract_answer(
                    text, extract_from_boxed=extract_from_boxed, extract_regex=regex, relaxed=relaxed
                )
                if extracted_answer is not None:
                    break
        else:
            extracted_answer = extract_answer(
                text, extract_from_boxed=extract_from_boxed, extract_regex=extract_regex, relaxed=relaxed
            )

        if extracted_answer is not None:
            extracted_answer = normalize_extracted_answer(extracted_answer)

        parsed_letter = None
        if extracted_answer is not None:
            if len(extracted_answer) == 1:
                parsed_letter = extracted_answer.upper()
            elif len(extracted_answer) > 1:
                # try to extract the letter from extracted answer, useful to match <A>, {A}, *A*, etc.
                match = re.findall(r"\b[A-Z]\b(?!.*\b[A-Z]\b)", extracted_answer, re.DOTALL)
                if len(match) > 0:
                    parsed_letter = match[-1].strip().upper()

        # adapted from https://artificialanalysis.ai/methodology/intelligence-benchmarking#intelligence-index-evaluation-suite-overview
        if parsed_letter is None:
            # the letter may be wrapped after the colon ("Answer: **C**", "Answer: (C)", "Answer: `C`"); if such a
            # final line were not matched, an earlier "Answer: X" the model withdrew would be scored instead
            # a letter opened with "(", "[" or "`" must be closed the same way, so "Answer: (A common ..." is not A
            match = re.findall(
                r"(?i)[\*\_]{0,2}Answer[\*\_]{0,2}\s*:[\s\*\_]{0,4}\s*"
                r"(?:\(([A-Z])\)|\[([A-Z])\]|`([A-Z])`|([A-Z])(?![a-zA-Z0-9]))",
                text,
            )
            if match:
                parsed_letter = next(letter for letter in match[-1] if letter).upper()

        LOG.info(
            f"Final parsed letter: {parsed_letter}, extract_from_boxed: {extract_from_boxed}, "
            f"extract_regex: {extract_regex}, extracted_answer: {extracted_answer}, relaxed: {relaxed}"
        )

        return parsed_letter

    jsonl_file = eval_config.input_file
    with open(jsonl_file, "rt", encoding="utf-8") as fin:
        data = [json.loads(line) for line in fin]
    with open(jsonl_file, "wt", encoding="utf-8") as fout:
        for sample in tqdm(data):
            # Per-sample values override config defaults for backward compatibility
            extract_from_boxed = sample.get("extract_from_boxed", eval_config.extract_from_boxed)
            extract_regex = sample.get("extract_regex", eval_config.extract_regex)
            relaxed = sample.get("relaxed", eval_config.relaxed)
            sample["predicted_answer"] = extract_letter(
                sample["generation"],
                extract_from_boxed=extract_from_boxed,
                extract_regex=extract_regex,
                relaxed=relaxed,
            )
            sample["symbolic_correct"] = sample["predicted_answer"] == sample["expected_answer"]
            fout.write(json.dumps(sample) + "\n")
