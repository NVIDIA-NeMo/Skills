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

import inspect
from functools import wraps
from typing import Callable

import typer
from typer.models import ParameterInfo

from nemo_skills.code_execution import SANDBOX_REMOVED_MESSAGE

app = typer.Typer(no_args_is_help=True, pretty_exceptions_enable=False)

DEPRECATION_NOTICE = (
    "WARNING: NeMo-Skills is deprecated and will be archived soon. "
    "Please move to NeMo-Gym: https://github.com/NVIDIA-NeMo/Gym"
)


@app.callback()
def print_deprecation_notice():
    """NeMo-Skills is deprecated and will be archived soon. Please move to NeMo-Gym."""
    typer.secho(DEPRECATION_NOTICE, fg=typer.colors.YELLOW, err=True)


# Options that started the code-execution sandbox, which has been removed.
REMOVED_SANDBOX_OPTIONS = (
    "with_sandbox",
    "keep_mounts_for_sandbox",
    "sandbox_mounts",
    "sandbox_container",
    "sandbox_env_overrides",
)


def check_no_sandbox_options(kwargs: dict):
    """Fails with a pointer to NeMo-Gym if a removed sandbox option is requested.

    Commands accept unknown options and pass them on, so a removed --with_sandbox flag would otherwise
    reach the underlying script and fail there with an unclear error.
    Removed options that are passed but switched off (e.g. with_sandbox=False from an existing config)
    are dropped from kwargs, so those callers keep working.
    """
    requested = [name for name in REMOVED_SANDBOX_OPTIONS if kwargs.get(name)]
    ctx = kwargs.get("ctx")
    for arg in getattr(ctx, "args", None) or []:
        if arg.startswith("--") and arg[2:].split("=", 1)[0].replace("-", "_") in REMOVED_SANDBOX_OPTIONS:
            requested.append(arg)
    if requested:
        raise ValueError(f"{', '.join(requested)} needs the code-execution sandbox. {SANDBOX_REMOVED_MESSAGE}")
    for name in REMOVED_SANDBOX_OPTIONS:
        kwargs.pop(name, None)


def typer_unpacker(f: Callable):
    """from https://github.com/fastapi/typer/issues/279"""

    @wraps(f)
    def wrapper(*args, **kwargs):
        check_no_sandbox_options(kwargs)
        # Get the default function argument that aren't passed in kwargs via the
        # inspect module: https://stackoverflow.com/a/12627202
        missing_default_values = {
            k: v.default
            for k, v in inspect.signature(f).parameters.items()
            if v.default is not inspect.Parameter.empty and k not in kwargs
        }

        for name, func_default in missing_default_values.items():
            # If the default value is a typer.Option or typer.Argument, we have to
            # pull either the .default attribute and pass it in the function
            # invocation, or call it first.
            if isinstance(func_default, ParameterInfo):
                if callable(func_default.default):
                    kwargs[name] = func_default.default()
                else:
                    kwargs[name] = func_default.default
                if kwargs[name] is ...:
                    raise TypeError(f"Missing required argument: '{name}'")

        # Call the wrapped function with the defaults injected if not specified.
        return f(*args, **kwargs)

    return wrapper
