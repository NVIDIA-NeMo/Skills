# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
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
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Tuple

from nemo_skills.code_execution import SANDBOX_REMOVED_MESSAGE
from nemo_skills.evaluation.evaluator.base import BaseEvaluatorConfig
from nemo_skills.evaluation.evaluator.code import preprocess_code
from nemo_skills.utils import get_logger_name, nested_dataclass

LOG = logging.getLogger(get_logger_name(__file__))

LIVECODEBENCH_GIT_URL = "git+https://github.com/wasiahmad/livecodebench.git"


@nested_dataclass(kw_only=True)
class LiveCodeBenchEvaluatorConfig(BaseEvaluatorConfig):
    language: str = "python"  # use either "python" or "cpp"
    test_file: str = None
    interpreter: str = "python"  # only "python": "pypy3" needed the removed code-execution sandbox
    timeout: int = 6
    num_processes: int = 12


def _preprocess_and_validate_file(jsonl_file: str, language: str) -> Tuple[List[Dict[str, Any]], str]:
    """
    Reads a JSONL file, preprocesses samples, and validates the release version.
    This function consolidates logic previously duplicated in both evaluation functions.
    """
    with open(jsonl_file, "r", encoding="utf-8") as f_in:
        samples = [preprocess_code(json.loads(line), language) for line in f_in]

    if not samples:
        raise ValueError(f"No samples found in {jsonl_file}")

    # Validate that all samples share the same release version
    versions = {s["release_version"] for s in samples}
    if len(versions) > 1:
        raise ValueError(f"All samples should have the same release version. Found: {versions}")
    release_version = versions.pop()

    # Prepare samples for evaluation
    for s in samples:
        s["question_id"] = s["task_id"]  # Required by the evaluator
        s["code_list"] = [s["completion"]]

    # Overwrite the file with the processed samples
    with open(jsonl_file, "w", encoding="utf-8") as f_out:
        f_out.writelines(json.dumps(sample) + "\n" for sample in samples)

    return samples, release_version


def _postprocess_results(jsonl_file: str, samples: List[Dict[str, Any]]):
    """
    Reads evaluation results, merges them into the samples, and saves the final output.
    This function consolidates logic previously duplicated in both evaluation functions.
    """
    results_file = jsonl_file[:-6] + "_eval_results.json"
    with open(results_file, "r", encoding="utf-8") as f_in:
        eval_grades = json.load(f_in)

    with open(jsonl_file, "w", encoding="utf-8") as f_out:
        for s in samples:
            s["graded_list"] = eval_grades["eval"][s["task_id"]]["graded_list"]
            f_out.write(json.dumps(s) + "\n")

    # Move eval file to ensure metrics are recomputed if run again
    shutil.move(results_file, jsonl_file[:-6] + "_eval_results-saved.json")
    LOG.info(f"Finished processing {jsonl_file}, results saved.")


def _install_packages_locally(interpreter: str):
    """Installs packages on the local machine."""
    try:
        from livecodebench.evaluate import evaluate

        return evaluate  # Return the function if already installed
    except ImportError:
        LOG.info("Package 'livecodebench' not found. Attempting to install...")
        try:
            # Use the specified python interpreter for installation
            pip_executable = sys.executable if interpreter == "python" else interpreter
            subprocess.check_call([pip_executable, "-m", "pip", "install", LIVECODEBENCH_GIT_URL])
            LOG.info("Package installed successfully!")
            from livecodebench.evaluate import evaluate

            return evaluate
        except (subprocess.CalledProcessError, ImportError) as e:
            LOG.error(f"Failed to install/import 'livecodebench'. Please install it manually. Error: {e}")
            raise


def _eval_livecodebench_locally(eval_config: LiveCodeBenchEvaluatorConfig):
    """Evaluation running on the local machine."""
    evaluate_fn = _install_packages_locally(eval_config.interpreter)
    if not evaluate_fn:
        return

    jsonl_file = eval_config.input_file
    LOG.info(f"Processing file: {jsonl_file} locally")
    try:
        samples, release_version = _preprocess_and_validate_file(jsonl_file, eval_config.language)
    except ValueError as e:
        LOG.error(f"Skipping {jsonl_file} due to pre-processing error: {e}")

    if eval_config.language == "python":
        release_version = f"release_{release_version}"

    evaluate_fn(
        custom_output_file=jsonl_file,
        release_version=release_version,
        k_list=[1],
        language=eval_config.language,
        test_file=eval_config.test_file,
        num_process_evaluate=eval_config.num_processes,
        timeout=eval_config.timeout,
    )

    _postprocess_results(jsonl_file, samples)


def eval_livecodebench(cfg):
    """Main entry point for LiveCodeBench evaluation."""
    eval_config = LiveCodeBenchEvaluatorConfig(_init_nested=True, **cfg)

    if eval_config.interpreter == "pypy3":
        raise ValueError(f"interpreter=pypy3 needs the code-execution sandbox. {SANDBOX_REMOVED_MESSAGE}")
    if eval_config.language == "python" and eval_config.interpreter != "python":
        raise ValueError("Python interpreter must be 'python'.")
    if eval_config.language == "cpp" and eval_config.interpreter != "python":
        LOG.warning(
            f"For C++ evaluation, the harness must be run with 'python'. "
            f"Ignoring configured interpreter '{eval_config.interpreter}' and using 'python'."
        )
        eval_config.interpreter = "python"

    _eval_livecodebench_locally(eval_config)
