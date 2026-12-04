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

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from torchx.specs.api import AppState

from nemo_skills.pipeline.prepare_data import prepare_data


def run_prepare(executor, experiment):
    config = {"executor": executor, "env_vars": ["NEMO_SKILLS_DATA_DIR=/data"]}
    with patch("nemo_skills.pipeline.prepare_data._run_cmd", return_value=experiment):
        return prepare_data(
            ctx=SimpleNamespace(args=["aime25"]),
            cluster=config,
            data_dir="/data" if executor != "none" else None,
        )


@pytest.mark.parametrize("executor", ["none", "local"])
def test_successful_local_preparation_returns_experiment(executor):
    experiment = SimpleNamespace(jobs=[SimpleNamespace(id="prepare", state=AppState.SUCCEEDED)])
    assert run_prepare(executor, experiment) is experiment


@pytest.mark.parametrize("state", [AppState.FAILED, AppState.CANCELLED, AppState.UNKNOWN])
@pytest.mark.parametrize("executor", ["none", "local"])
def test_unsuccessful_local_preparation_raises(executor, state):
    jobs = [SimpleNamespace(id="first", state=AppState.SUCCEEDED), SimpleNamespace(id="second", state=state)]
    with pytest.raises(RuntimeError, match=f"second ended with {state}"):
        run_prepare(executor, SimpleNamespace(jobs=jobs))


def test_local_preparation_without_a_job_raises():
    with pytest.raises(RuntimeError, match="did not launch a local job"):
        run_prepare("none", SimpleNamespace(jobs=[]))


def test_slurm_returns_submitted_experiment_without_waiting():
    experiment = object()
    assert run_prepare("slurm", experiment) is experiment
