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

"""The code-execution sandbox has been removed: everything that asked for it fails with a pointer to NeMo-Gym."""

from importlib import import_module

import pytest
from typer.testing import CliRunner

from nemo_skills.code_execution import SANDBOX_REMOVED_MESSAGE
from nemo_skills.evaluation.evaluator import REMOVED_SANDBOX_EVAL_TYPES, evaluate, get_evaluator_class
from nemo_skills.evaluation.evaluator.livecodebench import eval_livecodebench
from nemo_skills.inference.generate import GenerationTaskConfig
from nemo_skills.pipeline.app import DEPRECATION_NOTICE, check_no_sandbox_options
from nemo_skills.pipeline.cli import app, eval, generate, run_cmd, start_server, wrap_arguments
from nemo_skills.pipeline.utils.eval import get_benchmark_args_from_module

GYM_POINTER = "https://github.com/NVIDIA-NeMo/Gym"

SANDBOX_DATASETS = ["ccc", "icpc", "ioi", "scicode", "minif2f", "mobench", "proofnet", "putnam-bench"]


def test_message_points_to_gym():
    assert GYM_POINTER in SANDBOX_REMOVED_MESSAGE


@pytest.mark.parametrize(
    "command,kwargs",
    [
        (generate, {"with_sandbox": True}),
        (eval, {"with_sandbox": True}),
        (eval, {"keep_mounts_for_sandbox": True}),
        (run_cmd, {"with_sandbox": True}),
        (run_cmd, {"sandbox_container": "my-sandbox"}),
        (start_server, {"with_sandbox": True}),
    ],
)
def test_sandbox_options_as_kwargs_fail(command, kwargs):
    with pytest.raises(ValueError, match="needs the code-execution sandbox") as exc:
        command(**kwargs)
    assert GYM_POINTER in str(exc.value)


@pytest.mark.parametrize(
    "arguments",
    [
        "--with_sandbox echo hi",
        "--with-sandbox echo hi",
        "--keep_mounts_for_sandbox ++foo=1",
        "--sandbox_container=my-sandbox echo hi",
        "--sandbox-mounts /a:/b echo hi",
        "++foo=1 --sandbox_env_overrides=A=1",
    ],
)
def test_sandbox_options_as_leftover_flags_fail(arguments):
    """Commands accept unknown options, so removed flags show up in ctx.args."""
    with pytest.raises(ValueError, match="needs the code-execution sandbox") as exc:
        run_cmd(ctx=wrap_arguments(arguments))
    assert GYM_POINTER in str(exc.value)


@pytest.mark.parametrize("arguments", ["echo sandbox", "++eval_type=math ++prompt_config=generic/math", "--foo=1"])
def test_other_arguments_pass(arguments):
    check_no_sandbox_options({"ctx": wrap_arguments(arguments), "with_sandbox": False})


def test_switched_off_sandbox_options_are_dropped():
    """Existing configs that pass with_sandbox=False (or similar) keep working."""
    kwargs = {
        "ctx": wrap_arguments("echo hi"),
        "with_sandbox": False,
        "keep_mounts_for_sandbox": False,
        "sandbox_mounts": None,
        "sandbox_container": "",
        "sandbox_env_overrides": [],
        "expname": "test",
    }
    check_no_sandbox_options(kwargs)
    assert set(kwargs) == {"ctx", "expname"}


@pytest.mark.parametrize("command", [generate, eval, run_cmd])
def test_command_accepts_with_sandbox_false(command):
    """with_sandbox=False reaches no command signature; the call goes on and fails later on the missing arguments."""
    with pytest.raises(Exception) as exc:
        command(with_sandbox=False, keep_mounts_for_sandbox=False)
    assert "needs the code-execution sandbox" not in str(exc.value)
    assert "unexpected keyword argument" not in str(exc.value)


def test_start_server_with_sandbox_false_reaches_command(monkeypatch):
    def stop(**kwargs):
        raise RuntimeError("reached launch_server")

    monkeypatch.setattr("nemo_skills.pipeline.start_server.launch_server", stop)
    with pytest.raises(RuntimeError, match="reached launch_server"):
        start_server(model="m", server_type="vllm", server_gpus=1, with_sandbox=False)


@pytest.mark.parametrize(
    "cli_args",
    [
        ["start_server", "--model", "m", "--server_type", "vllm", "--server_gpus", "1", "--with_sandbox"],
        ["generate", "--output_dir", "/tmp/out", "--server_type", "openai", "--with_sandbox"],
        ["eval", "--output_dir", "/tmp/out", "--benchmarks", "gsm8k", "--server_type", "openai", "--with-sandbox"],
        ["run_cmd", "--with_sandbox", "echo", "hi"],
    ],
)
def test_cli_with_sandbox_fails_and_prints_notice(cli_args):
    result = CliRunner().invoke(app, cli_args)
    assert isinstance(result.exception, ValueError), result.output
    assert GYM_POINTER in str(result.exception)
    assert DEPRECATION_NOTICE in result.output


def test_code_execution_in_generate_config_fails():
    with pytest.raises(ValueError, match="code_execution=True needs the code-execution sandbox") as exc:
        GenerationTaskConfig(
            input_file="input.jsonl",
            output_file="output.jsonl",
            prompt_format="openai",
            server={"server_type": "openai", "model": "server-model"},
            code_execution=True,
        )
    assert GYM_POINTER in str(exc.value)


@pytest.mark.parametrize("eval_type", sorted(REMOVED_SANDBOX_EVAL_TYPES))
def test_removed_eval_types_fail(eval_type):
    with pytest.raises(ValueError, match=f"eval_type={eval_type} needs the code-execution sandbox") as exc:
        evaluate(eval_type, {"input_file": "output.jsonl"})
    assert GYM_POINTER in str(exc.value)
    with pytest.raises(ValueError, match="needs the code-execution sandbox"):
        get_evaluator_class(eval_type, {})


def test_livecodebench_pypy3_fails():
    with pytest.raises(ValueError, match="interpreter=pypy3 needs the code-execution sandbox"):
        eval_livecodebench({"input_file": "output.jsonl", "interpreter": "pypy3"})


@pytest.mark.parametrize("dataset", SANDBOX_DATASETS)
def test_sandbox_datasets_fail_before_data_checks(dataset):
    """`ns eval` refuses these benchmarks with the Gym pointer, even before their data is prepared."""
    module = import_module(f"nemo_skills.dataset.{dataset}")
    assert module.REQUIRES_SANDBOX is True
    with pytest.raises(ValueError, match=f"Benchmark {dataset} needs the code-execution sandbox") as exc:
        get_benchmark_args_from_module(
            benchmark_module=module,
            benchmark=dataset,
            split=None,
            cluster_config={"executor": "none", "containers": {}},
            data_path="/does/not/exist",
            is_on_cluster=False,
            eval_requires_judge=False,
        )
    assert GYM_POINTER in str(exc.value)
