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

import asyncio
import copy
import hashlib
import json
import logging
import os
import random
import shlex
import shutil
import socket
import sys
import tempfile
import uuid
from dataclasses import field
from enum import Enum
from functools import partial
from pathlib import Path
from urllib.parse import urlsplit

import hydra
import tomlkit
import yaml
from omegaconf import OmegaConf

from nemo_skills.inference.eval.claude_code_trajectory import convert_claude_code_stream_to_atif
from nemo_skills.inference.eval.first_request_proxy import capture_first_llm_request
from nemo_skills.inference.eval.git_sanitization import rewrite_legacy_git_cleanup
from nemo_skills.inference.eval.opencode_trajectory import convert_opencode_session_to_atif
from nemo_skills.inference.generate import GenerationTask
from nemo_skills.inference.model import server_params
from nemo_skills.prompt.utils import get_config_path
from nemo_skills.utils import (
    get_help_message,
    get_logger_name,
    nested_dataclass,
    setup_logging,
)

LOG = logging.getLogger(get_logger_name(__file__))


class SupportedAgentFrameworks(str, Enum):
    swe_agent = "swe_agent"
    openhands = "openhands"
    mini_swe_agent = "mini_swe_agent"
    opencode = "opencode"
    claude_code = "claude_code"
    gold_patch = "gold_patch"
    model_patch = "model_patch"


class SupportedAgentTasks(str, Enum):
    issue_resolution = "issue_resolution"
    rubric_generation = "rubric_generation"
    verification = "verification"


SUPPLIED_PATCH_FRAMEWORKS = frozenset(
    {
        SupportedAgentFrameworks.gold_patch,
        SupportedAgentFrameworks.model_patch,
    }
)
OPENSANDBOX_AGENT_FRAMEWORKS = frozenset(
    {
        SupportedAgentFrameworks.mini_swe_agent,
        SupportedAgentFrameworks.swe_agent,
        SupportedAgentFrameworks.openhands,
        SupportedAgentFrameworks.opencode,
        SupportedAgentFrameworks.claude_code,
    }
)


# OpenCode is installed from npm (not git). Pin matches NeMo Gym v0.5.0's default.
OPENCODE_NPM_PACKAGE = "opencode-ai"
OPENCODE_DEFAULT_VERSION = "1.17.11"
OPENCODE_NODE_VERSION = "22.15.0"
OPENCODE_PROVIDER_ID = "nemo"
OPENCODE_DEFAULT_OUTPUT_TOKEN_MAX = 131072

# Claude Code is installed from npm so benchmark runs can pin the harness version.
CLAUDE_CODE_NPM_PACKAGE = "@anthropic-ai/claude-code"
CLAUDE_CODE_DEFAULT_VERSION = "2.1.259"
CLAUDE_CODE_NODE_VERSION = "22.15.0"
CLAUDE_CODE_ALLOWED_TOOLS = "Bash,Read,Edit,Write,Glob,Grep"
CLAUDE_CODE_EFFORT_LEVELS = frozenset({"low", "medium", "high", "xhigh", "max", "auto"})


def _build_musl_node_runtime_command() -> str:
    """Copy Alpine's Node runtime into /root/node so it survives task-container mounting."""
    node_wrapper = (
        "#!/bin/sh\n"
        'runtime_dir=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)\n'
        'case "$(uname -m)" in aarch64|arm64) musl_arch=aarch64 ;; *) musl_arch=x86_64 ;; esac\n'
        'exec "$runtime_dir/lib/ld-musl-$musl_arch.so.1" --library-path "$runtime_dir/lib" '
        '"$runtime_dir/bin/node-native" "$@"\n'
    )
    return (
        "mkdir -p /root/node/bin /root/node/lib && "
        'cp -L "$(command -v node)" /root/node/bin/node-native && '
        "cp -L /lib/ld-musl-${MUSL_ARCH}.so.1 /root/node/lib/ && "
        "cp -L /lib/ld-musl-${MUSL_ARCH}.so.1 /root/node/lib/libc.musl-${MUSL_ARCH}.so.1 && "
        "NODE_LIBRARIES=$(ldd /root/node/bin/node-native) && "
        'printf "%s\\n" "$NODE_LIBRARIES" | '
        "awk '$3 ~ /^\\// {print $3} $1 ~ /^\\// {print $1}' | "
        'while IFS= read -r library; do cp -L "$library" /root/node/lib/ || exit 1; done && '
        f"printf %s {shlex.quote(node_wrapper)} >/root/node/bin/node && "
        "chmod 755 /root/node/bin/node && "
        "/root/node/bin/node --version"
    )


def build_task_env_activation_command() -> str:
    """Shell snippet that puts the task's Python environment first on PATH.

    The image's default PATH resolves a bare ``python`` to the base conda interpreter, which lacks the task's
    dependencies. Agents that run commands in a plain non-interactive shell (OpenCode) therefore need the
    environment on PATH explicitly, since ``conda activate`` does not persist into the agent's tool subshells.
    Handles /opt/miniconda3/envs/testbed (SWE-bench, SWE-Gym, SWE-rebench) and /testbed/.venv (R2E-Gym).
    Always exits 0, so it is safe in an ``&&`` chain on images with neither environment.
    """
    return (
        "if [ -d /opt/miniconda3/envs/testbed ]; then "
        "    export PATH=/opt/miniconda3/envs/testbed/bin:$PATH && "
        "    export CONDA_PREFIX=/opt/miniconda3/envs/testbed CONDA_DEFAULT_ENV=testbed; "
        "elif [ -x /testbed/.venv/bin/python ]; then "
        "    export PATH=/testbed/.venv/bin:$PATH && "
        "    export VIRTUAL_ENV=/testbed/.venv; "
        "fi"
    )


def build_opencode_install_command(version: str) -> str:
    """Build an OpenCode installer for glibc and Alpine/musl task containers."""
    version = shlex.quote(version)
    return (
        "rm -rf /root/opencode /root/node && "
        "mkdir -p /root/opencode && "
        'case "$(uname -m)" in '
        "    aarch64|arm64) export NODE_ARCH=arm64 MUSL_ARCH=aarch64 "
        "        OPENCODE_MUSL_PACKAGE=opencode-linux-arm64-musl ;; "
        "    *) export NODE_ARCH=x64 MUSL_ARCH=x86_64 "
        "        OPENCODE_MUSL_PACKAGE=opencode-linux-x64-baseline-musl ;; "
        "esac && "
        "if [ -f /etc/alpine-release ]; then "
        "    apk add --no-cache nodejs npm && "
        f"   npm install -g --prefix /root/opencode {OPENCODE_NPM_PACKAGE}@{version} "
        f"${{OPENCODE_MUSL_PACKAGE}}@{version} && "
        "    cp /root/opencode/lib/node_modules/${OPENCODE_MUSL_PACKAGE}/bin/opencode "
        "        /root/opencode/bin/opencode-native && "
        "    chmod 755 /root/opencode/bin/opencode-native && "
        "    ln -sf opencode-native /root/opencode/bin/opencode && "
        "    mkdir -p /root/opencode/lib && "
        "    cp -L /lib/ld-musl-${MUSL_ARCH}.so.1 /root/opencode/lib/ && "
        "    cp -L /lib/ld-musl-${MUSL_ARCH}.so.1 "
        "        /root/opencode/lib/libc.musl-${MUSL_ARCH}.so.1 && "
        "    cp -L /usr/lib/libstdc++.so.6 /usr/lib/libgcc_s.so.1 /root/opencode/lib/ && "
        "    touch /root/opencode/.musl && "
        f"   {_build_musl_node_runtime_command()}; "
        "else "
        f"   export NODE_VERSION={OPENCODE_NODE_VERSION} && "
        "    export NODE_ARCH=linux-${NODE_ARCH} && "
        "    mkdir -p /root/node && "
        "    curl -Lf "
        '        "https://nodejs.org/dist/v${NODE_VERSION}/node-v${NODE_VERSION}-${NODE_ARCH}.tar.gz" '
        "        -o /tmp/node.tar.gz && "
        "    tar -xzf /tmp/node.tar.gz -C /root/node --strip-components=1 && "
        "    export PATH=/root/node/bin:$PATH && "
        f"   npm install -g --prefix /root/opencode {OPENCODE_NPM_PACKAGE}@{version}; "
        "fi && "
        "export PATH=/root/opencode/bin:/root/node/bin:$PATH && "
        "opencode --version"
    )


def build_claude_code_install_command(version: str) -> str:
    """Build a Claude Code installer for glibc and Alpine/musl task containers."""
    version = shlex.quote(version)
    return (
        "rm -rf /root/claude-code /root/node && "
        'case "$(uname -m)" in '
        "    aarch64|arm64) export NODE_ARCH=arm64 MUSL_ARCH=aarch64 ;; "
        "    *) export NODE_ARCH=x64 MUSL_ARCH=x86_64 ;; "
        "esac && "
        "if [ -f /etc/alpine-release ]; then "
        "    apk add --no-cache nodejs npm && "
        f"   npm install -g --prefix /root/claude-code {CLAUDE_CODE_NPM_PACKAGE}@{version} && "
        f"   {_build_musl_node_runtime_command()}; "
        "else "
        f"   export NODE_VERSION={CLAUDE_CODE_NODE_VERSION} && "
        "    export NODE_ARCH=linux-${NODE_ARCH} && "
        "    mkdir -p /root/node && "
        "    curl -Lf "
        '        "https://nodejs.org/dist/v${NODE_VERSION}/node-v${NODE_VERSION}-${NODE_ARCH}.tar.gz" '
        "        -o /tmp/node.tar.gz && "
        "    tar -xzf /tmp/node.tar.gz -C /root/node --strip-components=1 && "
        "    export PATH=/root/node/bin:$PATH && "
        f"   npm install -g --prefix /root/claude-code {CLAUDE_CODE_NPM_PACKAGE}@{version}; "
        "fi && "
        "export PATH=/root/claude-code/bin:/root/node/bin:$PATH && "
        "claude --version"
    )


# These verifiers bind fixed localhost ports. Run only their verifier
# containers in private, network-disabled namespaces so concurrent
# multilingual evaluations cannot collide on the host network.
NETWORK_ISOLATED_VERIFIER_TASKS = frozenset(
    {
        "axios__axios-4731",
        "axios__axios-4738",
        "caddyserver__caddy-5995",
        "valkey-io__valkey-928",
    }
)

# This instance can deadlock its Gradle daemon under ARM emulation. Bound the
# failure cost without shortening verification for any other task.
VERIFIER_TEST_TIMEOUT_OVERRIDES = {
    "reactivex__rxjava-7597": 5 * 60,
}

# Everything mounted into Apptainer is staged in a scratch dir, so that agents can't access the original paths,
# which are usually on Lustre. We use node-local /raid/scratch if it exists, otherwise a dir inside the NS container.
SCRATCH_DIR = Path("/raid/scratch")
FALLBACK_SCRATCH_DIR = Path("/swe-bench-scratch")


def _deep_merge_dicts(base: dict, override: dict) -> dict:
    """Merge *override* into *base* in place, recursing into nested dicts."""
    for key, value in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge_dicts(base[key], value)
        else:
            base[key] = value
    return base


def append_extra_instructions(template: str, extra_instructions: str) -> str:
    """Append extra instructions, keeping them inside an ``<instructions>`` block when present."""
    extra_instructions = extra_instructions.strip()
    if not extra_instructions:
        return template
    template = template.rstrip()
    closing_tag = "</instructions>"
    if closing_tag in template:
        prefix, suffix = template.rsplit(closing_tag, maxsplit=1)
        return f"{prefix.rstrip()}\n\n{extra_instructions}\n{closing_tag}{suffix}\n"
    return f"{template}\n\n{extra_instructions}\n"


def build_direct_agent_user_prompt(problem_statement: str, extra_instructions: str) -> str:
    """Combine a benchmark problem and extra instructions into one user prompt."""
    extra_instructions = extra_instructions.strip()
    if not extra_instructions:
        return problem_statement
    else:
        return f"{problem_statement.rstrip()}\n\n{extra_instructions}\n"


def write_solution_dir(solution_dir: Path, model_patch: str, messages: list[dict]) -> None:
    """Write a patch and its agent trajectory (OpenAI Chat Completions format) as files for the verifier."""
    if solution_dir.exists():
        shutil.rmtree(solution_dir)
    (solution_dir / "trajectory").mkdir(parents=True)
    (solution_dir / "model.patch").write_text(model_patch)

    def to_text(content) -> str:
        # Content is either a string or a list of text parts
        return content if isinstance(content, str) else "".join(part["text"] for part in content)

    # When creating tool_call_<ID>.json files and tool_output_<ID>.txt files,
    # use the tool call ids for <ID> if they are present,
    # otherwise use 1,2,3,... according to the tool call order,
    # and assume that this order matches between assistant turns and tool outputs.
    tool_calls_have_ids = True
    for message in messages:
        if message["role"] == "assistant":
            for tool_call in message.get("tool_calls") or []:
                if tool_call.get("id") is None:
                    tool_calls_have_ids = False
                    break
            if not tool_calls_have_ids:
                break
        elif message["role"] == "tool":
            if message.get("tool_call_id") is None:
                tool_calls_have_ids = False
                break

    turn_dir = None
    turn_number = 0
    tool_msg_number = 0
    for message in messages:
        if message["role"] == "assistant":
            turn_number += 1
            tool_msg_number = 0
            turn_dir = solution_dir / "trajectory" / f"turn{turn_number:04d}"
            turn_dir.mkdir()
            if message.get("reasoning_content"):
                (turn_dir / "reasoning.txt").write_text(message["reasoning_content"])
            if message.get("content"):
                (turn_dir / "message.txt").write_text(to_text(message["content"]))
            for number, tool_call in enumerate(message.get("tool_calls") or [], start=1):
                tool_call_id = tool_call["id"] if tool_calls_have_ids else number
                (turn_dir / f"tool_call_{tool_call_id}.json").write_text(json.dumps(tool_call["function"], indent=2))
        elif turn_dir is None:
            # Record the system and user prompts
            with open(solution_dir / f"{message['role']}_prompt.txt", "a") as f:
                f.write(to_text(message["content"]) + "\n")
        elif message["role"] == "tool":
            tool_msg_number += 1
            tool_call_id = message["tool_call_id"] if tool_calls_have_ids else tool_msg_number
            (turn_dir / f"tool_output_{tool_call_id}.txt").write_text(to_text(message["content"]))
        elif message["role"] == "user":
            with open(turn_dir / "user_message.txt", "a") as f:
                f.write(to_text(message["content"]) + "\n")
        else:
            raise ValueError(f"Unexpected message role in trajectory: {message['role']}")


def transform_litellm_reasoning_request(request: dict) -> dict:
    """Promote LiteLLM reasoning fields to the top-level key expected by vLLM."""

    def duplicate_reasoning_content_keys(value):
        if isinstance(value, dict):
            duplicated = {key: duplicate_reasoning_content_keys(item) for key, item in value.items()}
            if "reasoning_content" in value and "reasoning" not in value:
                duplicated["reasoning"] = duplicated["reasoning_content"]
            return duplicated
        if isinstance(value, list):
            return [duplicate_reasoning_content_keys(item) for item in value]
        return value

    transformed = copy.deepcopy(request)
    if "messages" in transformed:
        transformed["messages"] = duplicate_reasoning_content_keys(transformed["messages"])
        for message in transformed["messages"]:
            if not isinstance(message, dict) or message.get("role") != "assistant" or message.get("reasoning"):
                continue
            provider_fields = message.get("provider_specific_fields")
            if isinstance(provider_fields, dict) and provider_fields.get("reasoning"):
                message["reasoning"] = provider_fields["reasoning"]
    return transformed


def get_claude_code_api_base(api_base: str) -> str:
    """Return the server root expected by ANTHROPIC_BASE_URL."""
    normalized = api_base.rstrip("/")
    if normalized.endswith("/v1"):
        normalized = normalized[:-3]
    return normalized


def build_claude_code_settings(
    agent_config: dict,
    *,
    api_base: str,
    model: str,
    context_window: int,
    tokens_to_generate: int | None = None,
    effort: str | None = None,
    disable_thinking: bool = False,
) -> dict:
    """Build explicit settings for a deterministic, unattended Claude Code run."""
    if context_window <= 0:
        raise ValueError("claude_code_context_window must be greater than zero.")
    settings = _deep_merge_dicts({}, copy.deepcopy(agent_config) if agent_config else {})
    env = settings.setdefault("env", {})
    if not isinstance(env, dict):
        raise ValueError("Claude Code settings env must be a dictionary.")
    env.update(
        {
            "ANTHROPIC_BASE_URL": get_claude_code_api_base(api_base),
            "ANTHROPIC_API_KEY": "EMPTY",
            "ANTHROPIC_AUTH_TOKEN": "EMPTY",
            "ANTHROPIC_DEFAULT_OPUS_MODEL": model,
            "ANTHROPIC_DEFAULT_SONNET_MODEL": model,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": model,
            "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(context_window),
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS": "1",
            "CLAUDE_CODE_MAX_RETRIES": "2",
            "DISABLE_AUTOUPDATER": "1",
            "DISABLE_UPDATES": "1",
        }
    )
    if tokens_to_generate is not None:
        env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(tokens_to_generate)
    if disable_thinking:
        env["MAX_THINKING_TOKENS"] = "0"
        env.pop("CLAUDE_CODE_EFFORT_LEVEL", None)
        env.pop("CLAUDE_CODE_ALWAYS_ENABLE_EFFORT", None)
    elif effort is not None:
        if effort not in CLAUDE_CODE_EFFORT_LEVELS:
            raise ValueError(
                f"Unsupported claude_code_effort: {effort}. "
                f"Choose one of: {', '.join(sorted(CLAUDE_CODE_EFFORT_LEVELS))}."
            )
        env["CLAUDE_CODE_EFFORT_LEVEL"] = effort
    if "CLAUDE_CODE_EFFORT_LEVEL" in env:
        # Model aliases used with vLLM are not recognized as Claude models, so
        # explicitly enable effort transmission for those custom identifiers.
        env["CLAUDE_CODE_ALWAYS_ENABLE_EFFORT"] = "1"
    return settings


def transform_claude_code_request(request: dict, chat_template_kwargs: dict) -> dict:
    """Apply vLLM chat-template controls to a request created by Claude Code."""
    request = copy.deepcopy(request)
    existing_kwargs = request.get("chat_template_kwargs", {})
    if not isinstance(existing_kwargs, dict):
        existing_kwargs = {}
    request["chat_template_kwargs"] = _deep_merge_dicts(existing_kwargs, copy.deepcopy(chat_template_kwargs))

    if chat_template_kwargs.get("enable_thinking") is False:
        # MAX_THINKING_TOKENS=0 asks Claude Code not to request thinking, but
        # custom model aliases can still receive its default effort=high.
        # Explicit chat-template controls are authoritative for vLLM.
        request["chat_template_kwargs"].pop("reasoning_effort", None)
        request.pop("thinking", None)
        output_config = request.get("output_config")
        if isinstance(output_config, dict):
            output_config.pop("effort", None)
            if not output_config:
                request.pop("output_config")

    return request


def build_clean_patch_commands(patch_path: str) -> tuple[str, str]:
    """Build shell commands that diff against the working state before an agent run."""
    setup = (
        "PATCH_START_COMMIT=$(git rev-parse HEAD) && "
        "PATCH_BASE_INDEX=$(mktemp /tmp/nemo-base-index.XXXXXX) && "
        'rm -f "$PATCH_BASE_INDEX" && '
        'GIT_INDEX_FILE="$PATCH_BASE_INDEX" git read-tree "$PATCH_START_COMMIT" && '
        'GIT_INDEX_FILE="$PATCH_BASE_INDEX" git add -u && '
        'PATCH_BASE_TREE=$(GIT_INDEX_FILE="$PATCH_BASE_INDEX" git write-tree) && '
        'rm -f "$PATCH_BASE_INDEX" && '
        "PATCH_BASE_UNTRACKED=$(mktemp /tmp/nemo-preexisting-untracked.XXXXXX) && "
        'git ls-files --others --exclude-standard -z >"$PATCH_BASE_UNTRACKED"'
    )
    collect = (
        "PATCH_INDEX=$(mktemp /tmp/nemo-patch-index.XXXXXX) && "
        'rm -f "$PATCH_INDEX" && '
        'GIT_INDEX_FILE="$PATCH_INDEX" git read-tree "$PATCH_BASE_TREE" && '
        'GIT_INDEX_FILE="$PATCH_INDEX" git add -A && '
        'if [ -s "$PATCH_BASE_UNTRACKED" ]; then '
        'GIT_INDEX_FILE="$PATCH_INDEX" git reset -q "$PATCH_BASE_TREE" '
        '--pathspec-from-file="$PATCH_BASE_UNTRACKED" --pathspec-file-nul; '
        "fi && "
        'GIT_INDEX_FILE="$PATCH_INDEX" git diff --binary --cached "$PATCH_BASE_TREE" -- '
        f">{shlex.quote(patch_path)} && "
        'rm -f "$PATCH_INDEX" "$PATCH_BASE_UNTRACKED"'
    )
    return setup, collect


def build_committed_patch_commands(
    base_commit: str,
    patch_path: str,
    *,
    repo_dir: str = "/testbed",
) -> tuple[str, str]:
    """Build commands that collect only commits after the benchmark base commit.

    DeepSWE v1.1 uses this contract in its Harbor ``[[verifier.collect]]`` hook.
    The setup is intentionally a no-op: unlike working-tree collection, the
    benchmark base commit is immutable and uncommitted changes must be ignored.
    """
    collect = (
        f"(cd {shlex.quote(repo_dir)} && "
        f"git -c safe.directory={shlex.quote(repo_dir)} diff --binary "
        f"{shlex.quote(base_commit)} HEAD >{shlex.quote(patch_path)})"
    )
    return "true", collect


def build_opencode_config(
    agent_config: dict,
    api_base: str,
    model: str,
    context_window: int,
    temperature: float,
    top_p: float,
    top_k: int | None,
    extra_body: dict,
    agent_max_turns: int,
    tokens_to_generate: int | None = None,
) -> dict:
    """Build the OpenCode JSON config used to point the CLI at a local OpenAI-compatible server."""
    config = _deep_merge_dicts({}, copy.deepcopy(agent_config) if agent_config else {})
    config.setdefault(
        "permission",
        {
            "bash": "allow",
            "edit": "allow",
            "webfetch": "allow",
        },
    )
    providers = config.setdefault("provider", {})
    nemo = providers.setdefault(
        OPENCODE_PROVIDER_ID,
        {
            "npm": "@ai-sdk/openai-compatible",
            "name": "Nemo-Skills LLM server",
        },
    )
    nemo.setdefault("npm", "@ai-sdk/openai-compatible")
    nemo.setdefault("options", {}).update(
        {
            "baseURL": api_base,
            "apiKey": "EMPTY",
        }
    )
    models = nemo.setdefault("models", {})
    model_entry = models.get(model, {}) if isinstance(models.get(model), dict) else {}
    _deep_merge_dicts(
        model_entry,
        {
            "id": model,
            "name": model,
            # OpenCode only forwards an agent temperature for models that declare
            # temperature support.
            "temperature": True,
            "tool_call": True,
            "limit": {
                "context": context_window,
                "output": (
                    tokens_to_generate if tokens_to_generate is not None else OPENCODE_DEFAULT_OUTPUT_TOKEN_MAX
                ),
            },
        },
    )
    if extra_body or top_k is not None:
        model_options = model_entry.setdefault("options", {})
        if not isinstance(model_options, dict):
            raise ValueError("OpenCode model options must be a dictionary.")
        _deep_merge_dicts(model_options, copy.deepcopy(extra_body))
        if top_k is not None:
            model_options["top_k"] = top_k
    models[model] = model_entry
    agents = config.setdefault("agent", {})
    agent_name = config.get("default_agent") or "build"
    primary_agent = agents.get(agent_name, {}) if isinstance(agents.get(agent_name), dict) else {}
    primary_agent.update(
        {
            "temperature": temperature,
            "top_p": top_p,
            "steps": agent_max_turns,
        }
    )
    agents[agent_name] = primary_agent
    title_agent = agents.get("title", {}) if isinstance(agents.get("title"), dict) else {}
    title_agent["disable"] = True
    agents["title"] = title_agent
    return config


class SupportedDatasetTypes(str, Enum):
    swe_bench = "swe_bench"
    swe_bench_pro = "swe_bench_pro"
    swe_bench_pro_v2 = "swe_bench_pro_v2"
    swe_rebench_v2 = "swe_rebench_v2"
    deep_swe = "deep_swe"  # note: deepswe evaluation logic is implemented in deepswe.py
    senior_swe_bench = "senior_swe_bench"  # Harbor grading in senior_swe_bench.py
    scale_swe = "scale_swe"  # Native F2P/P2P grading in scale_swe.py


# Like nemo_skills.inference.generate.InferenceConfig, except most parameters are not passed by default
# because they may not be supported by all LLM servers.
@nested_dataclass(kw_only=True)
class SweBenchInferenceConfig:
    temperature: float = 0.0  # Temperature of 0 means greedy decoding
    top_k: int | None = None
    top_p: float = 0.95
    min_p: float | None = None
    random_seed: int | None = None
    tokens_to_generate: int | None = None
    repetition_penalty: float | None = None
    top_logprobs: int | None = None

    extra_body: dict = field(default_factory=dict)  # Any other extra params passed with extra_body argument


# Converts the parameter names above to the corresponding OpenAI parameter names.
NS_TO_OPENAI_PARAM = {
    # Officially part of the OpenAI Chat Completions API.
    "tokens_to_generate": "max_tokens",
    "top_logprobs": "top_logprobs",
    "random_seed": "seed",
    # Not in the official API, but still supported by some servers, e.g. vllm.
    "top_k": "top_k",
    "min_p": "min_p",
    "repetition_penalty": "repetition_penalty",
    # temperature and top_p are passed as separate SWE-agent parameters.
}


# Converts the parameter names above to the corresponding parameters in OpenHands's LLM config.
# https://github.com/All-Hands-AI/OpenHands/blob/main/openhands/core/config/llm_config.py#L12
NS_TO_OPENHANDS_PARAM = {
    # Passed as dedicated parameters.
    "tokens_to_generate": "max_output_tokens",
    "top_k": "top_k",
    "random_seed": "seed",
    # Passed via the completion_kwargs parameter.
    "min_p": None,
    "repetition_penalty": None,
    "top_logprobs": None,
    # temperature and top_p are passed separately.
}


# not inheriting since most parameters are not supported because we don't use our model client here
# TODO: should we fix that?
@nested_dataclass(kw_only=True)
class SweBenchGenerationConfig:
    input_file: str  # Path to the input file with data
    output_file: str  # Where to save the generations

    agent_framework: SupportedAgentFrameworks  # Which agentic framework to use
    # JSONL output containing pre-generated patches, keyed by instance_id. Required for model_patch.
    model_patch_file: str | None = None

    # SWE-agent/OpenHands/mini-SWE-agent repo URL & commit. Passed to git clone & git checkout respectively.
    # Default behavior:
    # - If multilingual=True, will use a branch in our fork of SWE-agent/OpenHands with better multilingual support.
    # - Otherwise, will use the HEAD commit in the official SWE-agent/OpenHands repo.
    # For OpenCode and Claude Code, agent_framework_repo is unused (npm install).
    # agent_framework_commit is the npm package version.
    agent_framework_repo: str | None = None
    agent_framework_commit: str | None = None

    # SWE-agent/OpenHands/OpenCode/Claude Code configuration file path.
    # If None, will use the default for the chosen framework
    agent_config: str | None = None
    # Markdown prompts appended, in order, to the native task instructions for every agent framework.
    # Names without a slash are resolved in eval/swe-bench/common. Use [] to add nothing.
    # If None, defaults to [solution-originality, no-test-edits] for issue resolution,
    # [rubric-independence] for rubric generation and [review-independence] for verification.
    extra_instructions: list[str] | None = None
    agent_max_turns: int = 100  # Max agent iterations
    # Save every transformed LLM request for proxy-backed harnesses. Intended only for debugging.
    capture_all_llm_requests: bool = False
    # If True, run the agent container without network access.
    # With the Apptainer backend, only supported for mini-swe-agent. With OpenSandbox, supported for all frameworks.
    block_network: bool = False

    opencode_context_window: int = 262144  # Context window advertised to OpenCode
    claude_code_context_window: int = 262144  # Context window advertised to Claude Code

    # Served model name used by Claude Code. Only set this if you are using a custom --served-model-name in vllm args.
    # Deprecated, you don't need to override --served-model-name or pass this anymore.
    claude_code_model: str | None = None
    # Claude Code effort level. Defaults to reusing ++inference.extra_body.chat_template_kwargs.reasoning_effort.
    # Deprecated, set via ++inference instead.
    claude_code_effort: str | None = None

    # Enables multilingual mode. Intended for datasets such as SWE-bench Multilingual.
    # For OpenHands, this runs a different entrypoint script within the OH repo that adds multilingual-specific features.
    # For SWE-agent, this changes the default config to multilingual.yaml, which uses language-specific prompting.
    multilingual: bool = False

    # If specified, enables SWE-Zero (execution-free) mode.
    # This will override container_formatter during inference and run all instances in this container instead,
    # cloning the repo to /testbed before running the agent.
    # This does not affect evaluation, which still runs in the container_formatter containers.
    swe_zero_container: str | None = None

    # Enables functionality for the rubric-based agentic verifier pipeline. Only works for mini-swe-agent.
    # If set to 'rubric_generation' or 'verification', will use the corresponding default config file,
    # the ludwig-n/mini-swe-agent fork, and enable other features, such as auto-skipping verification for empty patches.
    agent_task: SupportedAgentTasks = SupportedAgentTasks.issue_resolution
    # Only for agent_task=verification. If True, the verifier gets the solution as a /solution_<run_id> directory
    # with model.patch and the agent trajectory split into per-turn files.
    verifier_sees_traj: bool = False

    # Whether to run evaluation. If False, will only run inference (trajectory/patch generation).
    evaluate: bool = True

    # OpenSandbox runs the agent and verifier remotely; model serving stays on the GPU nodes.
    execution_backend: str = "apptainer"  # apptainer | opensandbox
    opensandbox: dict = field(default_factory=dict)  # OpenSandboxExecutor options; credentials come from env.
    opensandbox_proxy_host: str | None = (
        None  # Auto-detect inside the job; optionally override the coordinator interface.
    )

    # Native Scale-SWE evaluation runs with the host network, matching AweAgent's Docker bridge behavior.
    # When enabled, mount a usable resolver configuration into the verifier container. Agent inference and
    # other benchmarks retain their existing network behavior. Set scale_swe_eval_resolv_conf to override
    # automatic resolver discovery on clusters with a non-standard systemd-resolved setup.
    scale_swe_verifier_network: bool = True
    scale_swe_eval_resolv_conf: str | None = None

    # Which dataset type we're running on. This determines which evaluation harness is used.
    dataset_type: SupportedDatasetTypes = SupportedDatasetTypes.swe_bench

    # URL of the evaluation harness repo to pass to git clone. Defaults to our fork of SWE-bench with local evaluation
    eval_harness_repo: str = "https://github.com/Kipok/SWE-bench.git"
    eval_harness_commit: str = "HEAD"  # Which commit to use when cloning the eval harness repo

    setup_timeout: int = 60 * 20  # Timeout to download & install the agent framework and the eval harness, in seconds
    swebench_tests_timeout: int = 60 * 30  # Timeout for the tests after applying the patch, in seconds

    # How many times to try running inference & evaluation commands until they produce a valid output file
    max_retries: int = 3

    # Interval between retries, in seconds.
    # Selected randomly between min_retry_interval and max_retry_interval every time an instance is retried,
    # in order to avoid too many instances making network requests at the same time.
    min_retry_interval: int = 60
    max_retry_interval: int = 180

    inference: SweBenchInferenceConfig = field(default_factory=SweBenchInferenceConfig)  # LLM call parameters
    # Inference server configuration {server_params}
    server: dict = field(default_factory=dict)

    max_samples: int = -1  # If > 0, will stop after generating this many samples. Useful for debugging
    skip_filled: bool = False  # If True, will skip the generations that are already in the output file
    # If True, persist failed instances and continue processing the rest of the shard.
    continue_on_error: bool = False

    # Maximum number of concurrent agent rollouts and per-instance evaluations in each job.
    # Each rollout sends 1 request to the LLM server at a time, so this also limits concurrent model requests.
    max_concurrent_requests: int = 512
    # chunk the dataset into equal sized parts and index into them
    num_chunks: int | None = None  # if specified, will split the data into chunks and only generate for one chunk
    chunk_id: int | None = None  # if specified, will index the specified chunk only

    # if False, will not add num_generated_tokens and generation_time values.
    # Useful when running judge jobs to keep the original generation statistics
    add_generation_stats: bool = True
    generation_key: str = "generation"
    async_position_key: str = "_async_position"  # key to use for preserving position in async loop in data dict
    dry_run: bool = False

    # if True, will move full generation to _full_generation key and keep cfg.generation_key without thinking tokens
    parse_reasoning: bool = False
    end_reasoning_string: str = "</think>"

    # Evaluation setup if requested. If eval_type is set to None, evaluation is skipped
    eval_type: str | None = None  # "lean4-proof", "math", etc.
    eval_config: dict = field(default_factory=dict)  # Config for the evaluator

    wait_for_sandbox: bool = False  # sandbox isn't used in this module

    def __post_init__(self):
        if self.extra_instructions is None:
            if self.agent_task == SupportedAgentTasks.issue_resolution:
                self.extra_instructions = ["solution-originality", "no-test-edits"]
            elif self.agent_task == SupportedAgentTasks.rubric_generation:
                self.extra_instructions = ["rubric-independence"]
            elif self.agent_task == SupportedAgentTasks.verification:
                self.extra_instructions = ["review-independence"]


cs = hydra.core.config_store.ConfigStore.instance()
cs.store(name="base_swebench_generation_config", node=SweBenchGenerationConfig)


class SweBenchGenerationTask(GenerationTask):
    def __init__(self, cfg: SweBenchGenerationConfig):
        self.cfg = cfg

        LOG.info(
            "Async loop is maintaining %d generations in parallel. "
            "Use max_concurrent_requests to control the number of concurrent requests.",
            self.cfg.max_concurrent_requests,
        )
        self.rollout_semaphore = asyncio.Semaphore(self.cfg.max_concurrent_requests)
        self.eval_semaphore = asyncio.Semaphore(self.cfg.max_concurrent_requests)

        # output_lock will be initialized when async_loop is called
        self.output_lock = None

        # needs to skip completed samples, not used otherwise
        self.cfg.prompt_format = "ns"

        if self.cfg.eval_type is not None:
            raise ValueError(
                "SWE-bench generation task does not support eval_type parameter. Evaluation is done automatically."
            )

        if (
            self.cfg.dataset_type
            in {
                SupportedDatasetTypes.swe_bench_pro,
                SupportedDatasetTypes.swe_bench_pro_v2,
            }
            and self.cfg.agent_framework == SupportedAgentFrameworks.openhands
        ):
            raise ValueError(
                "OpenHands is not supported for SWE-bench Pro V1 or V2. "
                "Use swe_agent, mini_swe_agent, opencode, or claude_code."
            )

        self.should_run_evaluation = False
        self.evaluator = None
        self._reasoning_warning_shown = False

        if self.cfg.execution_backend not in {"apptainer", "opensandbox"}:
            raise ValueError(f"Unknown execution_backend: {self.cfg.execution_backend}")
        self.opensandbox_executor = None
        if self.cfg.execution_backend == "opensandbox":
            from nemo_skills.inference.eval.opensandbox import OpenSandboxExecutor

            if self.cfg.agent_framework not in OPENSANDBOX_AGENT_FRAMEWORKS | SUPPLIED_PATCH_FRAMEWORKS:
                raise ValueError(f"Unsupported OpenSandbox agent framework: {self.cfg.agent_framework}.")
            if self.cfg.swe_zero_container is not None:
                raise ValueError("OpenSandbox + SWE-Zero is currently not supported.")
            self.opensandbox_executor = OpenSandboxExecutor(**self.cfg.opensandbox)
            if self.cfg.agent_framework in OPENSANDBOX_AGENT_FRAMEWORKS:
                if self.cfg.opensandbox_proxy_host is None:
                    self.cfg.opensandbox_proxy_host = self.opensandbox_executor.detect_proxy_host()
                    LOG.info("Detected OpenSandbox model proxy interface: %s", self.cfg.opensandbox_proxy_host)
                if not self.cfg.opensandbox_proxy_host or self.cfg.opensandbox_proxy_host in {
                    "localhost",
                    "127.0.0.1",
                    "0.0.0.0",
                    "::1",
                    "::",
                }:
                    raise ValueError(
                        "Set opensandbox_proxy_host to a coordinator interface reachable from OpenSandbox."
                    )

        if (
            self.cfg.block_network
            and self.cfg.execution_backend == "apptainer"
            and self.cfg.agent_framework != SupportedAgentFrameworks.mini_swe_agent
        ):
            raise ValueError("block_network=True under Apptainer is currently only supported for mini_swe_agent.")

        # Set up output folder,
        # making sure it is different for each random seed if we're running with --benchmarks=swe-bench:N
        # to avoid overwriting files.

        self.output_dir = Path(self.cfg.output_file).parent
        if self.cfg.inference.random_seed is not None:
            self.output_dir = self.output_dir / f"rs{self.cfg.inference.random_seed}"
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Set up the LLM API base URL.
        # Agent containers are launched with `--no-mount bind-paths`, so they have no
        # /etc/resolv.conf and cannot resolve node hostnames. Resolve the host here, where
        # DNS works, so the agent only ever receives a literal address.
        if "base_url" in self.cfg.server:
            self.api_base = self.cfg.server.base_url
        else:
            host = self.cfg.server.host
            try:
                host = socket.gethostbyname(host)
            except OSError:
                LOG.warning("Could not resolve server host %s, passing it through unchanged", host)
            self.api_base = f"http://{host}:{self.cfg.server.port}/v1"

        # Add SWE-Zero instruction for OpenCode and Claude Code.
        # For other harnesses we replace the agent_config entirely. See e.g. _run_openhands below.
        if (
            self.cfg.swe_zero_container is not None
            and self.cfg.agent_framework in [SupportedAgentFrameworks.opencode, SupportedAgentFrameworks.claude_code]
            and "swe-zero" not in self.cfg.extra_instructions
        ):
            self.cfg.extra_instructions.append("swe-zero")

        # Add OpenHands "use finish tool" instruction.
        if (
            self.cfg.agent_framework == SupportedAgentFrameworks.openhands
            and "openhands-use-finish-tool" not in self.cfg.extra_instructions
        ):
            self.cfg.extra_instructions.append("openhands-use-finish-tool")

        # Assert agentic verifiers are only used in mini-swe-agent, without SWE-Zero.
        if self.cfg.agent_task != SupportedAgentTasks.issue_resolution:
            if self.cfg.agent_framework != SupportedAgentFrameworks.mini_swe_agent:
                raise ValueError("Agentic verifiers are only supported in mini-swe-agent.")
            if self.cfg.swe_zero_container is not None:
                raise ValueError("Agentic verifiers with SWE-Zero are currently not supported.")
        if self.cfg.verifier_sees_traj and self.cfg.agent_task != SupportedAgentTasks.verification:
            raise ValueError("verifier_sees_traj is only supported with agent_task=verification.")

        # Install the agent framework and the SWE-bench evaluation harness.
        # Here's how it works (Apptainer backend only):
        #
        # 1. This code installs the agent framework and the eval harness in the Nemo-Skills container.
        #    All required files, venvs and dependencies are stored in /root.
        # 2. When we start SWE-bench containers via Apptainer, we mount /root to /root_mount.
        # 3. Inside of the child containers, we copy the required files from /root_mount to /root and run from there.
        #
        # The goal is to run inference & evaluation inside of the SWE-bench containers,
        # but avoid having to download & install everything in each container separately.

        common_setup_commands = []  # commands installing setup dependencies (e.g. uv)

        if self.opensandbox_executor is not None:
            # For OpenSandbox, we run the setup inside of per-task containers,
            # so git/curl/ca-certificates/make are not guaranteed to be present.
            # This installs them for both Ubuntu and Alpine.
            common_setup_commands.append(
                "if command -v apk >/dev/null 2>&1; then "
                "    apk info -e git curl ca-certificates make >/dev/null || "
                "    apk add --no-cache git curl ca-certificates make; "
                "else "
                "    dpkg -s git curl ca-certificates make >/dev/null 2>&1 || "
                "    (apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install "
                "    -y --no-install-recommends --no-upgrade git curl ca-certificates make); "
                "fi"
            )

        # Harbor-style OpenSandbox verifiers need the system tools above, but no Python runtime or evaluation harness.
        opensandbox_base_setup_commands = list(common_setup_commands)

        # Install uv.
        common_setup_commands.append(
            # install uv
            "export UV_INSTALL_DIR=/root/.local/bin && "
            "curl -Lf https://astral.sh/uv/install.sh | sh && "
            "export PATH=/root/.local/bin:$PATH && "
            # tell uv to store its data in /root/uv
            "export UV_PYTHON_INSTALL_DIR=/root/uv/python && "
            "export UV_TOOL_DIR=/root/uv/tool && "
            "export UV_TOOL_BIN_DIR=/root/uv/tool-bin"
        )

        agent_setup_commands = []  # commands installing the agent framework

        if self.cfg.agent_framework == SupportedAgentFrameworks.swe_agent:
            if self.cfg.multilingual:
                if self.cfg.agent_framework_repo is None:
                    self.cfg.agent_framework_repo = "https://github.com/ludwig-n/SWE-agent.git"
                if self.cfg.agent_framework_commit is None:
                    self.cfg.agent_framework_commit = "ns-swe-bench-multilingual"
            else:
                if self.cfg.agent_framework_repo is None:
                    self.cfg.agent_framework_repo = "https://github.com/SWE-agent/SWE-agent.git"
                if self.cfg.agent_framework_commit is None:
                    self.cfg.agent_framework_commit = "HEAD"

            agent_setup_commands.append(
                # clone the swe-agent repo
                "rm -rf /root/SWE-agent && "
                f"git clone {self.cfg.agent_framework_repo} /root/SWE-agent && "
                "cd /root/SWE-agent && "
                f"git checkout {self.cfg.agent_framework_commit} && "
                # make venv & install swe-agent dependencies
                "uv venv --python 3.12 --managed-python venv && "
                "source venv/bin/activate && "
                "uv pip install -e . && "
                "uv pip install litellm[mcp] && "  # fixes mcp import issue
                # force downgrade rich - newer versions cause the swe-agent logger to hang in some instances
                "uv pip install rich==14.2.0"
            )

        elif self.cfg.agent_framework == SupportedAgentFrameworks.mini_swe_agent:
            if self.cfg.agent_task != SupportedAgentTasks.issue_resolution:
                if self.cfg.agent_framework_repo is None:
                    self.cfg.agent_framework_repo = "https://github.com/ludwig-n/mini-swe-agent.git"
                if self.cfg.agent_framework_commit is None:
                    self.cfg.agent_framework_commit = "agentic-verifiers"  # based on v2.4.5
            else:
                if self.cfg.agent_framework_repo is None:
                    self.cfg.agent_framework_repo = "https://github.com/SWE-agent/mini-swe-agent.git"
                if self.cfg.agent_framework_commit is None:
                    self.cfg.agent_framework_commit = "v2.4.6"
            agent_setup_commands.append(
                # clone the mini-swe-agent repo
                "rm -rf /root/mini-swe-agent && "
                f"git clone {self.cfg.agent_framework_repo} /root/mini-swe-agent && "
                "cd /root/mini-swe-agent && "
                f"git checkout {self.cfg.agent_framework_commit} && "
                # make venv & install mini-swe-agent dependencies
                "uv venv --python 3.12 --managed-python venv && "
                "source venv/bin/activate && "
                "uv pip install -e . && "
                "uv pip install litellm[mcp] && "  # fixes mcp import issue
                # force downgrade rich - newer versions cause the mini-swe-agent logger to hang in some instances
                "uv pip install rich==14.2.0"
            )

        elif self.cfg.agent_framework == SupportedAgentFrameworks.openhands:
            if self.cfg.swe_zero_container is not None:
                if self.cfg.agent_framework_repo is None:
                    self.cfg.agent_framework_repo = "https://github.com/ludwig-n/OpenHands.git"
                if self.cfg.agent_framework_commit is None:
                    self.cfg.agent_framework_commit = "noexec-prompting-multilingual"
            elif self.cfg.multilingual:
                if self.cfg.agent_framework_repo is None:
                    self.cfg.agent_framework_repo = "https://github.com/ludwig-n/OpenHands.git"
                if self.cfg.agent_framework_commit is None:
                    self.cfg.agent_framework_commit = "ns-swe-bench-multilingual"
            else:
                if self.cfg.agent_framework_repo is None:
                    self.cfg.agent_framework_repo = "https://github.com/OpenHands/OpenHands.git"
                if self.cfg.agent_framework_commit is None:
                    # Latest version before the swe-bench eval code was moved into a separate repo.
                    # Future versions are not supported for now and will require significant changes.
                    self.cfg.agent_framework_commit = "1.2.1"

            agent_setup_commands.append(
                # install python 3.12 with uv, ensuring the python3.12 symlink is on PATH for later
                "export UV_PYTHON_BIN_DIR=/root/.local/bin && "
                "uv python install 3.12 && "
                # install poetry in an isolated environment
                "uv tool install poetry && "
                # add dir with poetry executable to PATH
                "export PATH=/root/uv/tool-bin:$PATH && "
                # set download links for jq and tmux depending on architecture
                "if [[ $(uname -m) == 'aarch64' || $(uname -m) == 'arm64' ]]; then "
                "    export TMUX_LINK=https://github.com/tmux/tmux-builds/releases/download/v3.6a/tmux-3.6a-linux-arm64.tar.gz && "
                "    export JQ_LINK=https://github.com/jqlang/jq/releases/download/jq-1.8.1/jq-linux-arm64; "
                "else "
                "    export TMUX_LINK=https://github.com/tmux/tmux-builds/releases/download/v3.6a/tmux-3.6a-linux-x86_64.tar.gz && "
                "    export JQ_LINK=https://github.com/jqlang/jq/releases/download/jq-1.8.1/jq-linux-amd64; "
                "fi && "
                # download tmux
                "mkdir -p /root/tmux && "
                "curl -Lf $TMUX_LINK -o /root/tmux/tmux.tar.gz && "
                "tar -xzf /root/tmux/tmux.tar.gz -C /root/tmux && "
                "chmod 777 /root/tmux/tmux && "
                # download jq
                "mkdir -p /root/jq && "
                "curl -Lf $JQ_LINK -o /root/jq/jq && "
                "chmod 777 /root/jq/jq && "
                # clone the openhands repo
                "rm -rf /root/OpenHands && "
                f"git clone {self.cfg.agent_framework_repo} /root/OpenHands && "
                "cd /root/OpenHands && "
                f"git checkout {self.cfg.agent_framework_commit} && "
                # skip installing playwright, it is only needed for browsing features
                "export INSTALL_PLAYWRIGHT=0 && "
                # tell poetry to create venvs and store them inside of the project folder (/root/OpenHands)
                "export POETRY_VIRTUALENVS_CREATE=true && "
                "export POETRY_VIRTUALENVS_IN_PROJECT=true && "
                # this will make a venv using poetry & install openhands dependencies
                # we no longer use 'make build' because it installs lots of unnecessary dependencies, e.g. frontend
                "make install-python-dependencies && "
                "poetry run python -m pip install datasets"
            )

        elif self.cfg.agent_framework == SupportedAgentFrameworks.opencode:
            if self.cfg.agent_framework_repo is not None:
                raise ValueError(
                    "OpenCode is installed from npm (opencode-ai), not git. "
                    "Unset ++agent_framework_repo and pin the package with "
                    f"++agent_framework_commit (default {OPENCODE_DEFAULT_VERSION})."
                )
            if self.cfg.agent_framework_commit is None:
                self.cfg.agent_framework_commit = OPENCODE_DEFAULT_VERSION
            agent_setup_commands.append(build_opencode_install_command(self.cfg.agent_framework_commit))

        elif self.cfg.agent_framework == SupportedAgentFrameworks.claude_code:
            if self.cfg.agent_framework_repo is not None:
                raise ValueError(
                    "Claude Code is installed from npm (@anthropic-ai/claude-code), not git. "
                    "Unset ++agent_framework_repo and pin the package with "
                    f"++agent_framework_commit (default {CLAUDE_CODE_DEFAULT_VERSION})."
                )
            if self.cfg.agent_framework_commit is None:
                self.cfg.agent_framework_commit = CLAUDE_CODE_DEFAULT_VERSION
            agent_setup_commands.append(build_claude_code_install_command(self.cfg.agent_framework_commit))

        elif self.cfg.agent_framework in {
            SupportedAgentFrameworks.gold_patch,
            SupportedAgentFrameworks.model_patch,
        }:
            pass  # no installation needed for supplied patches

        else:
            raise ValueError(
                f"Unsupported agent framework: {self.cfg.agent_framework}. "
                f"Supported frameworks: {', '.join(SupportedAgentFrameworks)}."
            )

        eval_setup_commands = []  # commands installing the evaluation harness

        if self.cfg.evaluate and self.cfg.dataset_type in [
            SupportedDatasetTypes.swe_bench,
            SupportedDatasetTypes.swe_bench_pro,
            SupportedDatasetTypes.swe_rebench_v2,
        ]:
            # Install the SWE-bench/SWE-bench-Pro/SWE-rebench-V2 evaluation harness.
            eval_setup_commands.append(
                # clone the repo
                "rm -rf /root/SWE-bench && "
                f"git clone {self.cfg.eval_harness_repo} /root/SWE-bench && "
                "cd /root/SWE-bench && "
                f"git checkout {self.cfg.eval_harness_commit} && "
                # make venv
                "uv venv --python 3.12 --managed-python venv"
            )
            if self.cfg.dataset_type != SupportedDatasetTypes.swe_rebench_v2:
                # install dependencies (not needed for swe-rebench-v2)
                eval_setup_commands.append("source venv/bin/activate && uv pip install -e .")

        if self.opensandbox_executor is None:
            # For Apptainer, run all commands with retries and timeout
            combined_setup_command = " && ".join(common_setup_commands + agent_setup_commands + eval_setup_commands)
            asyncio.run(self._execute_local_command(combined_setup_command, timeout=self.cfg.setup_timeout))
        else:
            # For OpenSandbox, we don't run the setup yet, only save the commands to be executed later.
            eval_common_setup_commands = (
                common_setup_commands if eval_setup_commands else opensandbox_base_setup_commands
            )
            self.opensandbox_setup_commands = {
                "agent": " && ".join(common_setup_commands + agent_setup_commands),
                "eval": " && ".join(eval_common_setup_commands + eval_setup_commands),
            }

        # Set up the scratch dir where Apptainer mounts are staged (see _execute_container_command)
        scratch_root = SCRATCH_DIR
        if not scratch_root.is_dir():
            LOG.warning(
                "%s does not exist, staging Apptainer mounts in %s inside the Nemo-Skills container instead.",
                SCRATCH_DIR,
                FALLBACK_SCRATCH_DIR,
            )
            scratch_root = FALLBACK_SCRATCH_DIR
            scratch_root.mkdir(exist_ok=True)
        self.scratch_dir = Path(tempfile.mkdtemp(dir=scratch_root, prefix="nemo-skills-swe-"))
        self.input_dir = self.scratch_dir / "input"
        self._scratch_artifacts: dict[Path, bytes] = {}
        self._ensure_scratch_dir()

    def _ensure_scratch_dir(self):
        """(Re)create the scratch dir and staged input if it vanished (e.g. node-local /raid/scratch got cleaned up)."""
        if not self.scratch_dir.is_dir():
            LOG.warning("Scratch dir %s disappeared, re-creating it.", self.scratch_dir)
        self.scratch_dir.mkdir(parents=True, exist_ok=True)
        if not (self.input_dir / Path(self.cfg.input_file).name).is_file():
            self.input_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.cfg.input_file, self.input_dir)
        for path, content in self._scratch_artifacts.items():
            if not path.is_file():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)

    def _write_scratch_artifact(self, path: Path, content: str | bytes) -> None:
        """Write and retain a generated input so scratch cleanup can be recovered before execution."""
        if isinstance(content, str):
            content = content.encode()
        self._scratch_artifacts[path] = content
        self._ensure_scratch_dir()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    def generate(self):
        try:
            super().generate()
        finally:
            shutil.rmtree(self.scratch_dir, ignore_errors=True)

    def log_example_prompt(self, data):
        return

    def setup_prompt(self):
        return

    def setup_llm(self):
        return

    def wait_for_server(self):
        # Supplied patches never talk to an LLM; skip the curl handshake that would hang forever
        # when ns eval is given a dummy --server_address to avoid spinning up vLLM.
        if self.cfg.agent_framework in {
            SupportedAgentFrameworks.gold_patch,
            SupportedAgentFrameworks.model_patch,
        }:
            LOG.info("Skipping server wait for %s (no LLM server required).", self.cfg.agent_framework)
            return
        super().wait_for_server()

    def setup_litellm_cache(self):
        return

    def cleanup_litellm_cache(self):
        return

    def preprocess_data(self, data):
        """For model_patch evaluation, keep only instances supplied in the patch file."""
        if self.cfg.agent_framework != SupportedAgentFrameworks.model_patch:
            return data

        if not hasattr(self, "_model_patches"):
            self._model_patches = self._load_model_patches()
        filtered_data = [
            data_point for data_point in data if str(data_point.get("instance_id")) in self._model_patches
        ]
        skipped = len(data) - len(filtered_data)
        if skipped:
            LOG.info("Skipping %d instances without entries in %s.", skipped, self.cfg.model_patch_file)
        return filtered_data

    async def evaluate_single_datapoint(self, data_point):
        # currently evaluation is done directly after generation already
        return data_point

    async def _execute_local_command(self, command, timeout=None):
        """Execute a command locally with retry logic."""
        for attempt in range(self.cfg.max_retries):
            try:
                # Create async subprocess
                process = await asyncio.create_subprocess_shell(f"/bin/bash -c {shlex.quote(command)}")

                # Wait for completion
                await asyncio.wait_for(process.communicate(), timeout=timeout)

                if process.returncode != 0:
                    raise ValueError(f"Command failed with return code {process.returncode}")

            except asyncio.TimeoutError:
                raise ValueError(f"Command timed out after {timeout} seconds: '{command}'")

            except Exception:
                if attempt < self.cfg.max_retries - 1:
                    retry_interval = random.randint(self.cfg.min_retry_interval, self.cfg.max_retry_interval)
                    LOG.warning(
                        "Attempt %d failed for command: '%s'. Retrying in %d seconds...",
                        attempt + 1,
                        command,
                        retry_interval,
                    )
                    if retry_interval > 0:
                        await asyncio.sleep(retry_interval)
                    continue
                else:
                    raise ValueError(f"All {self.cfg.max_retries} attempts failed for command: '{command}'")

            else:
                return

    async def _execute_container_command(
        self,
        data_point,
        command,
        expected_file_pattern,
        mode,
        timeout=100000,
        extra_apptainer_args="",
        extra_mounts=(),
    ):
        """
        Execute a command in an Apptainer container with retry logic.
        Mounts are (src, dst, read_only) tuples, in addition to the ones from _get_apptainer_mounts.

        NOTE: expected_file_pattern is expected to be a static path.
        Glob patterns (e.g. 'dir/*/*.json') are no longer accepted, since they can cause issues on Lustre filesystems.
        """
        self._ensure_scratch_dir()
        if getattr(self, "opensandbox_executor", None) is not None:
            # Fixed-port multilingual verifiers get a separate sandbox network rather
            # than sharing Apptainer's default host network.
            if extra_apptainer_args:
                raise RuntimeError("Apptainer-specific arguments are not supported with OpenSandbox.")
            return await self.opensandbox_executor.execute(
                data_point=data_point,
                command=command,
                expected_file=Path(expected_file_pattern),
                output_dir=self.output_dir,
                input_file=Path(self.cfg.input_file),
                setup_command=self.opensandbox_setup_commands[mode],
                setup_timeout=self.cfg.setup_timeout,
                mode=mode,
                agent_framework=self.cfg.agent_framework,
                timeout=timeout,
                extra_files=extra_mounts,
                proxy_host=self.cfg.opensandbox_proxy_host,
                block_network=self.cfg.block_network,
                stage_eval_harness=self.cfg.dataset_type
                in {
                    SupportedDatasetTypes.swe_bench,
                    SupportedDatasetTypes.swe_bench_pro,
                    SupportedDatasetTypes.swe_rebench_v2,
                },
                stage_eval_input=self.cfg.dataset_type != SupportedDatasetTypes.deep_swe,
            )

        mounts = self._get_apptainer_mounts(mode, data_point) + list(extra_mounts)

        # Commands to be executed in the Apptainer container, in order
        container_commands = []

        # Fix localhost URLs not working sometimes
        container_commands.append("echo '127.0.0.1 localhost' >/etc/hosts")

        if self.cfg.swe_zero_container is not None and mode == "agent":
            container_name = self.cfg.swe_zero_container

            # In SWE-Zero mode, we have to clone the repo inside of the container before running the agent.

            # repo_formatter tells us where to get the repo from: either from a URL or from a local mirror.
            # If repo_formatter is not set, we try to fetch it from GitHub using the "repo" column of the dataset.
            repo_formatter = data_point.get("repo_formatter", "https://github.com/{repo}")
            repo_url_or_path = repo_formatter.format(repo=data_point["repo"].removeprefix("https://github.com/"))
            if repo_url_or_path.startswith("/"):
                # If the repo is local, we need to mount it inside of Apptainer
                mounts.append((repo_url_or_path, "/instance_repo", True))
                repo_url_or_path = "/instance_repo"
                # Prevent "dubious ownership" errors
                container_commands.append("git config --global --add safe.directory /instance_repo")

            # Clone the repo.
            # This follows the procedure used for the official SWE-bench environments:
            # https://github.com/SWE-bench/SWE-bench/blob/7a6b44e4a82eece60ac06afd3042a76d8a95eec3/swebench/harness/test_spec/python.py#L274
            # with the following differences:
            #     1. we clone all branches because we can't always know which branch the commit is on,
            #     2. we compare commit times using Unix timestamps (%ct instead of %ci) to fix timezone issues.
            container_commands.append(
                # Remove existing repo if present
                "rm -rf /testbed && "
                # Clone the repo we need
                f"git clone -o origin {repo_url_or_path} /testbed && "
                "chmod -R 777 /testbed && "
                "cd /testbed && "
                f"git reset --hard {data_point['base_commit']} && "
                # Remove the remote and tags so the agent won't see newer commits
                "git remote remove origin && "
                # Remove only tags pointing to commits after target timestamp
                f"TARGET_TIMESTAMP=$(git show -s --format=%ct {data_point['base_commit']}) && "
                'git tag -l | while read tag; do TAG_COMMIT=$(git rev-list -n 1 "$tag"); TAG_TIME=$(git show -s --format=%ct "$TAG_COMMIT"); if [[ "$TAG_TIME" -gt "$TARGET_TIMESTAMP" ]]; then git tag -d "$tag"; fi; done && '
                "git reflog expire --expire=now --all && "
                "git gc --prune=now --aggressive && "
                # Verify future logs aren't available
                "AFTER_TIMESTAMP=$(($TARGET_TIMESTAMP + 1)) && "
                'COMMIT_COUNT=$(git log --oneline --all --since="$AFTER_TIMESTAMP" | wc -l) && '
                'if [ "$COMMIT_COUNT" -ne 0 ]; then '
                "    echo 'Exiting because future logs are visible after resetting the repo to the base commit.' && "
                "    echo 'This means something went wrong during the setup procedure.' && "
                "    exit 1; "
                "fi"
            )
        else:
            # In the general case, we use per-instance containers and expect the repo to already be cloned inside.

            # Get the container name from container_formatter
            container_name = data_point["container_formatter"].format(
                instance_id=data_point["instance_id"].replace("__", "_1776_")
            )

            if mode == "agent":
                # Get the folder where the repo is cloned inside the container. Some
                # benchmark releases use more than one image layout, so they can
                # provide an ordered list of candidate directories.
                container_repo_dirs = data_point.get("container_repo_dirs")
                dynamic_repo_dir = bool(container_repo_dirs)
                if dynamic_repo_dir:
                    candidates = " ".join(shlex.quote(path) for path in container_repo_dirs)
                    container_commands.append(
                        'container_repo_dir=""; '
                        f"for candidate in {candidates}; do "
                        'if git -C "$candidate" rev-parse --show-toplevel >/dev/null 2>&1; then '
                        'container_repo_dir="$candidate"; break; fi; '
                        "done; "
                        'test -n "$container_repo_dir"'
                    )
                    repo_cd = 'cd "$container_repo_dir"'
                else:
                    container_repo_dir = data_point.get("container_repo_dir", "/testbed")
                    repo_cd = f"cd {container_repo_dir}"

                # Normalize legacy dataset cleanup before any harness runs: deleting
                # packed-refs directly can remove the current branch as well.
                pre_commands = rewrite_legacy_git_cleanup(data_point.get("pre_commands", "").strip())
                if pre_commands:
                    container_commands.append(repo_cd)
                    container_commands.append(pre_commands)

                # If the repo is not in /testbed, copy it before running the agent
                if dynamic_repo_dir:
                    container_commands.append(
                        'if [ "$container_repo_dir" != /testbed ]; then '
                        'rm -rf /testbed && cp -r "$container_repo_dir" /testbed; '
                        "fi"
                    )
                elif container_repo_dir != "/testbed":
                    container_commands.append(f"cp -r {container_repo_dir} /testbed")

        container_commands.append(command)
        combined_command = " && ".join(container_commands)

        if mode == "eval" and data_point["instance_id"] in NETWORK_ISOLATED_VERIFIER_TASKS:
            extra_apptainer_args += " --net --network none "

        # Stage Apptainer mounts in a scratch directory to prevent the agent from accessing Lustre folders.
        # Read-only mounts are copied in.
        # Writable mounts start empty and are copied back to their original location after each attempt.
        # This makes them effectively "write-only" mounts.
        run_dir = Path(tempfile.mkdtemp(dir=self.scratch_dir))
        container_mounts = []
        for i, (src, dst, read_only) in enumerate(mounts):
            src, local = Path(src), run_dir / str(i)
            if src == Path("/root") or src.is_relative_to(self.scratch_dir):
                local = src
            elif not read_only:
                local.mkdir()
            elif src.is_dir():
                await asyncio.to_thread(shutil.copytree, src, local, symlinks=True)
            else:
                await asyncio.to_thread(shutil.copy2, src, local)
            container_mounts.append((local, dst, read_only))

        # Launch Apptainer container and execute the command
        mount_specs = [
            f"type=bind,src={src},dst={dst}{',ro' if read_only else ''}" for src, dst, read_only in container_mounts
        ]
        mount_args = " ".join(f"--mount {shlex.quote(mount_spec)}" for mount_spec in mount_specs)
        apptainer_cmd = (
            f"apptainer exec --writable-tmpfs --cleanenv --pid --no-mount home,tmp,bind-paths,cwd --pwd / "
            f"{mount_args} "
            f"{extra_apptainer_args} "
            f"{container_name} bash -c {shlex.quote(combined_command)}"
        )

        # Create logs directory if it doesn't exist
        logs_dir = self.output_dir / "apptainer_logs"
        logs_dir.mkdir(exist_ok=True)

        try:
            # Retry apptainer command up to max_retries times
            for attempt in range(self.cfg.max_retries):
                log_file_path = logs_dir / f"{data_point['instance_id']}_{mode}_attempt{attempt + 1}.log"
                LOG.info(
                    "Starting execution of an apptainer command (attempt %d of %d). Logs are available at %s",
                    attempt + 1,
                    self.cfg.max_retries,
                    log_file_path,
                )

                # Stream output to log file as it appears
                timed_out = False
                with open(log_file_path, "w") as log_file:
                    process = await asyncio.create_subprocess_shell(apptainer_cmd, stdout=log_file, stderr=log_file)
                    try:
                        await asyncio.wait_for(process.wait(), timeout=timeout)
                    except asyncio.TimeoutError:
                        process.kill()
                        await process.wait()
                        timed_out = True

                # Copy outputs from scratch back to their original location
                for (src, _, read_only), (local, _, _) in zip(mounts, container_mounts):
                    if not read_only:
                        await asyncio.to_thread(shutil.copytree, local, src, symlinks=True, dirs_exist_ok=True)

                file_exists = os.path.exists(expected_file_pattern)
                if process.returncode == 0 and file_exists:
                    return expected_file_pattern

                # Don't retry on timeout
                if timed_out or attempt == self.cfg.max_retries - 1:
                    LOG.error("Apptainer command failed. Check logs at: %s", log_file_path)
                    raise ValueError(
                        f"Job failed for {data_point['instance_id']} (return code {process.returncode}, "
                        f"timed out: {timed_out}, expected output file {expected_file_pattern} exists: {file_exists}). "
                        f"Check logs at: {log_file_path}."
                    )

                retry_interval = random.randint(self.cfg.min_retry_interval, self.cfg.max_retry_interval)
                LOG.warning(
                    "Attempt %d failed for instance %s. Retrying in %d seconds...",
                    attempt + 1,
                    data_point["instance_id"],
                    retry_interval,
                )
                await asyncio.sleep(retry_interval)
        finally:
            await asyncio.to_thread(shutil.rmtree, run_dir, ignore_errors=True)

    def _get_apptainer_mounts(self, mode: str, data_point: dict) -> list[tuple]:
        """Return the (src, dst, read_only) mounts used by agent and evaluation containers."""
        # /trajectories_mount starts empty and is copied back to output_dir after the run,
        # so any inputs for the container must be passed via extra_mounts instead.
        mounts = [
            ("/root", "/root_mount", True),
            (self.output_dir, "/trajectories_mount", False),
        ]
        if mode == "eval":
            # Mounts the folder with the input dataset. Used during evaluation.
            # DO NOT do this in agent mode, to prevent the agent from accessing privileged info e.g. gold patches.
            mounts.append((self.input_dir, "/input_mount", True))
        return mounts

    def _write_openhands_rollout_input(self, data_point: dict) -> Path:
        """Write one JSONL record for an OpenHands rollout into the scratch directory."""
        instance_token = hashlib.sha256(str(data_point["instance_id"]).encode()).hexdigest()[:20]
        host_path = self.scratch_dir / f"openhands_input_{instance_token}.jsonl"
        data_point_for_openhands = {
            # Include only the information OH needs, without exposing hidden info to the agent
            "instance_id": data_point["instance_id"],
            "repo": data_point.get("repo") or "repo",
            "base_commit": data_point["base_commit"],
            "problem_statement": data_point["problem_statement"],
            "version": data_point.get("version") or "1.0",
            "PASS_TO_PASS": [],
            "FAIL_TO_PASS": [],
        }
        if data_point.get("language"):
            data_point_for_openhands["language"] = data_point["language"]
        self._write_scratch_artifact(host_path, json.dumps(data_point_for_openhands, ensure_ascii=False) + "\n")
        return host_path

    async def _run_agent(self, data_point) -> str:
        """
        Runs the agent on one instance, dispatching to the configured agent framework.
        Returns the absolute (not mounted) path to a .jsonl file in the SWE-bench evaluation format.
        """
        if self.cfg.agent_framework == SupportedAgentFrameworks.swe_agent:
            return await self._run_swe_agent(data_point)
        if self.cfg.agent_framework == SupportedAgentFrameworks.mini_swe_agent:
            return await self._run_mini_swe_agent(data_point)
        if self.cfg.agent_framework == SupportedAgentFrameworks.openhands:
            return await self._run_openhands(data_point)
        if self.cfg.agent_framework == SupportedAgentFrameworks.opencode:
            return await self._run_opencode(data_point)
        if self.cfg.agent_framework == SupportedAgentFrameworks.claude_code:
            return await self._run_claude_code(data_point)
        if self.cfg.agent_framework == SupportedAgentFrameworks.gold_patch:
            return await self._get_gold_patch(data_point)
        if self.cfg.agent_framework == SupportedAgentFrameworks.model_patch:
            return await self._get_model_patch(data_point)
        raise ValueError(
            f"Unsupported agent framework: {self.cfg.agent_framework}. "
            f"Supported frameworks: {', '.join(f.value for f in SupportedAgentFrameworks)}."
        )

    @staticmethod
    def _uses_committed_patch_collection(data_point: dict) -> bool:
        """Whether this row follows the DeepSWE v1.1 committed-patch contract."""
        return data_point.get("patch_collection") == "base_commit_to_head"

    def _build_agent_patch_commands(self, data_point: dict, patch_path: str) -> tuple[str, str]:
        if self._uses_committed_patch_collection(data_point):
            return build_committed_patch_commands(data_point["base_commit"], patch_path)
        return build_clean_patch_commands(patch_path)

    def _get_extra_instructions(self, data_point: dict) -> str:
        """Load and concatenate the prompts selected via extra_instructions."""
        extra_instructions = self.cfg.extra_instructions.copy()

        # Add instruction to commit changes if the benchmark requires it.
        # For mini-swe-agent, we replace the agent_config entirely. See _run_mini_swe_agent below.
        if (
            self._uses_committed_patch_collection(data_point)
            and self.cfg.agent_framework != SupportedAgentFrameworks.mini_swe_agent
            and "commit-changes" not in extra_instructions
        ):
            extra_instructions.append("commit-changes")

        prompts = []
        for prompt_config in extra_instructions:
            if "/" not in prompt_config:
                prompt_config = f"eval/swe-bench/common/{prompt_config}"
            with open(get_config_path(prompt_config, config_extension="md"), "r") as f:
                prompts.append(f.read().strip())

        return "\n\n".join(prompts)

    def _get_terminal_error_metrics(self, error: Exception) -> dict:
        """Return fail-closed metrics for an agent rollout that raised."""
        metrics = {
            "resolved": False,
            "patch_exists": False,
            "patch_successfully_applied": False,
        }
        if self.cfg.dataset_type == SupportedDatasetTypes.swe_rebench_v2:
            metrics["f2p_pass_ratio"] = 0.0
            metrics["p2p_pass_ratio"] = 0.0
        return metrics

    def get_error_output(self, error: Exception, data_point: dict) -> dict:
        """Persist a stable SWE-bench row when one instance fails terminally."""
        error_details = {
            "error_type": type(error).__name__,
            "error_message": str(error),
        }
        return {
            "generation": "",
            "generation_error": error_details,
            "swe-bench-metrics": self._get_terminal_error_metrics(error),
            "swe-bench-outputs": {
                "model_name_or_path": self.cfg.server.get("model"),
                "instance_id": data_point.get("instance_id"),
                "model_patch": None,
                "generation_error": error_details,
            },
        }

    async def _run_swe_agent(self, data_point):
        """
        Runs SWE-agent on one instance.
        Returns the absolute (not mounted) path to a .jsonl file in the SWE-bench evaluation format.
        """
        if self.cfg.agent_config is None:
            if self.cfg.swe_zero_container is not None:
                self.cfg.agent_config = "eval/swe-bench/swe-agent/swe-zero"
            elif self.cfg.multilingual:
                self.cfg.agent_config = "eval/swe-bench/swe-agent/multilingual"
            else:
                self.cfg.agent_config = "eval/swe-bench/swe-agent/default"

        with open(get_config_path(self.cfg.agent_config), "r") as f:
            swe_agent_config = yaml.safe_load(f)
        try:
            instance_template = swe_agent_config["agent"]["templates"]["instance_template"]
        except (KeyError, TypeError) as error:
            raise ValueError("SWE-agent config must define agent.templates.instance_template.") from error
        instance_template = append_extra_instructions(instance_template, self._get_extra_instructions(data_point))

        completion_kwargs = {
            openai_param: getattr(self.cfg.inference, ns_param)
            for ns_param, openai_param in NS_TO_OPENAI_PARAM.items()
            if getattr(self.cfg.inference, ns_param) is not None
        }
        completion_kwargs.update(OmegaConf.to_container(self.cfg.inference.extra_body, resolve=True))
        if "top_logprobs" in completion_kwargs:
            completion_kwargs["logprobs"] = True
        if "reasoning_effort" in completion_kwargs:
            completion_kwargs["allowed_openai_params"] = ["reasoning_effort"]

        # Variables that will be available in prompt templates
        extra_fields = {}
        if self.cfg.multilingual or data_point.get("language"):
            extra_fields["language"] = data_point["language"]

        problem_statement = self._get_agent_problem_statement(data_point)
        committed_patch_path = f"/trajectories_mount/trajectories/{data_point['instance_id']}.model.patch"

        def build_swe_agent_command(api_base):
            committed_patch_collect = ""
            if self._uses_committed_patch_collection(data_point):
                _, patch_collect = self._build_agent_patch_commands(data_point, committed_patch_path)
                committed_patch_collect = f" && {patch_collect}"
            return (
                # copy installed repo & uv dir from /root_mount
                "cp -r /root_mount/SWE-agent /root && "
                "cp -r /root_mount/uv /root && "
                "cd /root/SWE-agent && "
                # run the agent
                f"/root/SWE-agent/venv/bin/python -m sweagent run "
                f"    --config /swe_agent_config.yaml "
                f"    --agent.templates.instance_template {shlex.quote(instance_template)} "
                f"    --agent.model.name hosted_vllm/{self.cfg.server.model} "
                f"    --agent.model.api_base {shlex.quote(api_base)} "
                f"    --agent.model.temperature {self.cfg.inference.temperature} "
                f"    --agent.model.top_p {self.cfg.inference.top_p} "
                f"    --agent.model.completion_kwargs {shlex.quote(json.dumps(completion_kwargs))} "
                f"    --agent.model.per_instance_call_limit {self.cfg.agent_max_turns} "
                f"    --env.deployment.type local "
                f"    --env.repo.type preexisting "
                f"    --env.repo.repo_name testbed "
                f"    --env.repo.base_commit {data_point['base_commit']} "
                f"    --problem_statement.text {shlex.quote(problem_statement)} "
                f"    --problem_statement.id {data_point['instance_id']} "
                f"    --problem_statement.extra_fields {shlex.quote(json.dumps(extra_fields))} "
                f"    --output_dir trajectories/root/{data_point['instance_id']} && "
                # move trajectories to the mounted directory
                f"cp -r trajectories /trajectories_mount/"
                f"{committed_patch_collect}"
            )

        # Execute SWE-agent command
        search_path = os.path.join(
            self.output_dir,
            "trajectories",
            "root",
            data_point["instance_id"],
            data_point["instance_id"],
            f"{data_point['instance_id']}.pred",
        )
        pred_file = await self._execute_agent_command_with_capture(
            data_point,
            build_swe_agent_command,
            search_path,
            request_transform=transform_litellm_reasoning_request,
            extra_mounts=[(get_config_path(self.cfg.agent_config), "/swe_agent_config.yaml", True)],
        )

        with open(pred_file, "r") as f:
            trajectory_dict = json.loads(f.read().strip())
        if self._uses_committed_patch_collection(data_point):
            host_patch = self.output_dir / "trajectories" / f"{data_point['instance_id']}.model.patch"
            trajectory_dict["model_patch"] = host_patch.read_text()

        # need to rename .pred to .jsonl
        pred_jsonl_file = pred_file.replace(".pred", ".jsonl")
        with open(pred_jsonl_file, "w") as f:
            f.write(json.dumps(trajectory_dict))

        # TODO: get num_generated_tokens and other stats from .traj file
        # looks like data['info']['model_stats']
        # {'instance_cost': 0, 'tokens_sent': 40858, 'tokens_received': 1775, 'api_calls': 9}

        return pred_jsonl_file

    async def _run_mini_swe_agent(self, data_point):
        """
        Runs mini-swe-agent on one instance.
        Returns the absolute (not mounted) path to a .jsonl file in the SWE-bench evaluation format.
        """
        is_issue_resolution = self.cfg.agent_task == SupportedAgentTasks.issue_resolution
        uses_committed_patch = is_issue_resolution and self._uses_committed_patch_collection(data_point)

        # Agentic verifier tasks, SWE-Zero, and benchmarks with committed patch collection use their own default configs.
        agent_config = self.cfg.agent_config
        if agent_config is None:
            if self.cfg.agent_task == SupportedAgentTasks.rubric_generation:
                agent_config = "eval/swe-bench/mini-swe-agent/rubric-generation"
            elif self.cfg.agent_task == SupportedAgentTasks.verification and self.cfg.verifier_sees_traj:
                agent_config = "eval/swe-bench/mini-swe-agent/verification-traj"
            elif self.cfg.agent_task == SupportedAgentTasks.verification:
                agent_config = "eval/swe-bench/mini-swe-agent/verification"
            elif self.cfg.swe_zero_container is not None:
                if uses_committed_patch:
                    raise ValueError("swe-zero + committed patch collection + mini-swe-agent is not supported")
                agent_config = "eval/swe-bench/mini-swe-agent/swe-zero"
            elif uses_committed_patch:
                agent_config = "eval/deep-swe/mini-swe-agent/swebench"
            else:
                agent_config = "eval/swe-bench/mini-swe-agent/swebench"

        completion_kwargs = {
            openai_param: getattr(self.cfg.inference, ns_param)
            for ns_param, openai_param in NS_TO_OPENAI_PARAM.items()
            if getattr(self.cfg.inference, ns_param) is not None
        }
        completion_kwargs.update(OmegaConf.to_container(self.cfg.inference.extra_body, resolve=True))
        if "top_logprobs" in completion_kwargs:
            completion_kwargs["logprobs"] = True
        if "reasoning_effort" in completion_kwargs:
            completion_kwargs["allowed_openai_params"] = ["reasoning_effort"]

        base_config_path = get_config_path(agent_config)
        with open(base_config_path, "r") as f:
            full_config = yaml.safe_load(f)

        # In agentic verifier mode, pass problem statement and data_point fields via config.
        # Note that template_vars is only supported in the ludwig-n/mini-swe-agent fork.
        # By default, keep old NS behavior.
        problem_statement = self._get_agent_problem_statement(data_point)
        if self.cfg.agent_task == SupportedAgentTasks.issue_resolution:
            task_arg = f"--task {shlex.quote(problem_statement)}"
        else:
            if "run" not in full_config:
                full_config["run"] = {}
            if "template_vars" not in full_config["run"]:
                full_config["run"]["template_vars"] = {}

            full_config["run"]["task"] = problem_statement
            full_config["run"]["template_vars"]["data_point"] = {
                k: data_point[k] for k in ["rubric_json", "model_patch"] if k in data_point
            }
            task_arg = ""

        instance_id = data_point["instance_id"]

        if "agent" not in full_config:
            full_config["agent"] = {}
        if "instance_template" not in full_config["agent"]:
            raise ValueError("mini-SWE-agent config must define agent.instance_template.")
        full_config["agent"]["instance_template"] = append_extra_instructions(
            full_config["agent"]["instance_template"],
            self._get_extra_instructions(data_point),
        )
        full_config["agent"]["step_limit"] = self.cfg.agent_max_turns

        if "model" not in full_config:
            full_config["model"] = {}
        if "model_kwargs" not in full_config["model"]:
            full_config["model"]["model_kwargs"] = {}

        full_config["model"]["model_kwargs"].update(
            {
                **completion_kwargs,
                "temperature": self.cfg.inference.temperature,
                "top_p": self.cfg.inference.top_p,
            }
        )

        host_config_path = self.scratch_dir / f"mini_swe_agent_config_{instance_id}.yaml"
        container_config_path = "/mini_swe_agent_config.yaml"
        committed_patch_path = f"/trajectories_mount/trajectories/{instance_id}.model.patch"
        agent_timeout_sec = (
            int(data_point["agent_timeout_sec"])
            if is_issue_resolution
            and getattr(self.cfg, "use_agent_timeouts", False)
            and data_point.get("agent_timeout_sec")
            else None
        )
        if agent_timeout_sec is not None and agent_timeout_sec <= 0:
            raise ValueError(f"agent_timeout_sec must be positive for {instance_id}.")

        extra_mounts = [(host_config_path, container_config_path, True)]

        if self.cfg.verifier_sees_traj:
            solution_dirname = f"solution_{json.loads(data_point['original_run_metadata'])['run_id']}"
            host_solution_dir = self.scratch_dir / "solutions" / instance_id / solution_dirname
            full_config["run"]["template_vars"]["solution_dir"] = f"/{solution_dirname}"
            extra_mounts.append((host_solution_dir, f"/{solution_dirname}", True))

        unix_socket = None
        extra_apptainer_args = ""
        forwarder_command = ""
        if self.cfg.block_network and self.cfg.execution_backend == "apptainer":
            # The container has no network, so LLM requests go through a local TCP -> Unix socket forwarder.
            # Unix socket paths are limited to 107 bytes, so don't use instance_id in the name.
            unix_socket = self.scratch_dir / f"{uuid.uuid4()}.sock"
            extra_mounts += [
                (unix_socket, "/llm.sock", True),
                (Path(__file__).parent / "uds_forwarder.py", "/uds_forwarder.py", True),
            ]
            extra_apptainer_args = " --net --network none "
            forwarder_command = "(/root/mini-swe-agent/venv/bin/python /uds_forwarder.py /llm.sock 8000 &) && "

        def build_mini_swe_agent_command(api_base):
            if self.cfg.block_network and self.cfg.execution_backend == "apptainer":
                # Set the base URL inside the Apptainer container to 127.0.0.1:8000.
                # The forwarder (uds_forwarder.py) will listen at that port
                # and forward requests to the Unix socket at /llm.sock.
                # Our proxy will listen there and forward requests to the actual LLM.
                api_base = urlsplit(api_base)._replace(netloc="127.0.0.1:8000").geturl()
            full_config["model"]["model_kwargs"]["api_base"] = api_base
            self._write_scratch_artifact(host_config_path, yaml.dump(full_config))

            setup = (
                "cp -r /root_mount/mini-swe-agent /root && "
                "cp -r /root_mount/uv /root && "
                f"{forwarder_command}"
                # Put the task env on PATH so the agent's local shell commands use it, not the base conda python.
                # The agent itself is launched via its absolute venv path, so it is unaffected.
                f"{build_task_env_activation_command()} && "
                "cd /root/mini-swe-agent && "
                "export MSWEA_CONFIGURED=true && "
                f"export MSWEA_MINI_CONFIG_PATH={container_config_path} && "
                "export MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT=3"
            )
            agent_command = (
                "/root/mini-swe-agent/venv/bin/python -m minisweagent.run.mini "
                f"--config {container_config_path} "
                f"--model hosted_vllm/{self.cfg.server.model} "
                f"{task_arg} "
                f"--output trajectories/{instance_id}.traj.json "
                f"--yolo "
                "--exit-immediately"
            )
            if agent_timeout_sec is None:
                committed_patch_collect = ""
                if uses_committed_patch:
                    _, patch_collect = self._build_agent_patch_commands(data_point, committed_patch_path)
                    committed_patch_collect = f"mkdir -p /trajectories_mount/trajectories && {patch_collect} && "
                return (
                    f"{setup} && {agent_command} && "
                    "mkdir -p /trajectories_mount/trajectories && "
                    f"{committed_patch_collect}"
                    "cp -r trajectories/* /trajectories_mount/trajectories/"
                )

            # Harbor's timeout is enforced inside the task container so the shell can still
            # capture and return the working-tree patch before the outer sandbox is torn down.
            mounted_trajectory = f"/trajectories_mount/trajectories/{instance_id}.traj.json"
            native_trajectory = f"/root/mini-swe-agent/trajectories/{instance_id}.traj.json"
            partial_patch = committed_patch_path if uses_committed_patch else f"/tmp/{instance_id}.model.patch"
            patch_setup, patch_collect = self._build_agent_patch_commands(data_point, partial_patch)
            fallback_script = (
                "import json, os; "
                "from pathlib import Path; "
                "patch = Path(os.environ['PATCH_PATH']).read_text(); "
                "output = Path(os.environ['OUTPUT_PATH']); "
                "output.write_text(json.dumps({'info': {'submission': patch, "
                "'agent_exit_code': int(os.environ['AGENT_EXIT_CODE'])}}))"
            )
            return (
                "cd /testbed && "
                f"{patch_setup} && "
                f"{setup} && "
                "{ set +e; "
                f"timeout -k 30s {agent_timeout_sec}s {agent_command}; "
                "AGENT_EXIT_CODE=$?; "
                "set -e; "
                "cd /testbed && "
                f"mkdir -p {shlex.quote(str(Path(mounted_trajectory).parent))} && "
                f"{patch_collect} && "
                f'if [ "$AGENT_EXIT_CODE" -eq 0 ] && [ -s {shlex.quote(native_trajectory)} ]; then '
                f"cp {shlex.quote(native_trajectory)} {shlex.quote(mounted_trajectory)}; "
                "else "
                f"PATCH_PATH={shlex.quote(partial_patch)} "
                f"OUTPUT_PATH={shlex.quote(mounted_trajectory)} "
                'AGENT_EXIT_CODE="$AGENT_EXIT_CODE" '
                f"/root/mini-swe-agent/venv/bin/python -c {shlex.quote(fallback_script)}; "
                "fi; }"
            )

        search_path = os.path.join(self.output_dir, "trajectories", f"{instance_id}.traj.json")

        # If we are doing verification and the model patch is empty or missing,
        # skip the agent run and return a score of 0 for all rubric items.
        if (
            self.cfg.agent_task == SupportedAgentTasks.verification
            and not (data_point.get("model_patch") or "").strip()
        ):
            pred_file = search_path
            Path(pred_file).parent.mkdir(parents=True, exist_ok=True)
            rubric = json.loads(data_point.get("rubric_json", "{}"))
            zero_scores = {key: 0 for key in rubric}
            trajectory_dict = {"info": {"submission": json.dumps(zero_scores)}}
            LOG.info(
                "Skipping verification for instance %s because the model patch is empty or missing. "
                "Returning a score of 0 for all rubric items.",
                instance_id,
            )
        else:
            if self.cfg.verifier_sees_traj:
                write_solution_dir(host_solution_dir, data_point["model_patch"], data_point["messages"])
            # Execute mini-swe-agent command
            pred_file = await self._execute_agent_command_with_capture(
                data_point,
                build_mini_swe_agent_command,
                search_path,
                request_transform=transform_litellm_reasoning_request,
                extra_mounts=extra_mounts,
                unix_socket=unix_socket,
                extra_apptainer_args=extra_apptainer_args,
            )
            with open(pred_file, "r") as f:
                trajectory_dict = json.loads(f.read().strip())
            if uses_committed_patch:
                host_patch = self.output_dir / "trajectories" / f"{instance_id}.model.patch"
                trajectory_dict.setdefault("info", {})["submission"] = host_patch.read_text()

        pred_jsonl_file = pred_file.replace(".traj.json", ".jsonl")
        with open(pred_jsonl_file, "w") as f:
            trajectory_info = trajectory_dict.get("info", {})
            trajectory_info["model_name_or_path"] = self.cfg.server.model
            trajectory_info["instance_id"] = data_point["instance_id"]

            patch = trajectory_info.pop("submission", None)
            if not patch:
                patch = None
            elif not patch.endswith("\n"):
                patch += "\n"
            trajectory_info["model_patch"] = patch

            f.write(json.dumps(trajectory_info))

        return pred_jsonl_file

    async def _run_openhands(self, data_point):
        """
        Runs OpenHands on one instance.
        Returns the absolute (not mounted) path to a .jsonl file in the SWE-bench evaluation format.
        """
        if self.cfg.agent_config is None:
            self.cfg.agent_config = "eval/swe-bench/openhands/default"

        # Add parameters to config.toml

        with open(get_config_path(self.cfg.agent_config, config_extension="toml"), "r") as f:
            config = tomlkit.parse(f.read())
        extra_instructions = self._get_extra_instructions(data_point)

        config["llm"]["model"] |= {
            "model": self.cfg.server.model,
            "temperature": self.cfg.inference.temperature,
            "top_p": self.cfg.inference.top_p,
        }
        completion_kwargs = {}

        for ns_param, oh_param in NS_TO_OPENHANDS_PARAM.items():
            param_value = getattr(self.cfg.inference, ns_param)
            if param_value is not None:
                if oh_param is not None:
                    config["llm"]["model"][oh_param] = param_value
                else:
                    # If oh_param is None, that means there is no dedicated OH config option for this parameter,
                    # so we need to pass it via the completion_kwargs option.
                    completion_kwargs[NS_TO_OPENAI_PARAM[ns_param]] = param_value

        completion_kwargs.update(OmegaConf.to_container(self.cfg.inference.extra_body, resolve=True))
        if "top_logprobs" in completion_kwargs:
            completion_kwargs["logprobs"] = True
        if "reasoning_effort" in completion_kwargs:
            completion_kwargs["allowed_openai_params"] = ["reasoning_effort"]

        if completion_kwargs:
            config["llm"]["model"]["completion_kwargs"] = completion_kwargs

        # Folder to mount the rollout record into.
        # It's important that the name includes the original HF dataset name,
        # because OpenHands has internal checks for substrings like "swe-bench-live" in the name (case-insensitive)
        data_dir = "/root/" + data_point["dataset_name"].replace("/", "__")
        extra_mounts = [(self._write_openhands_rollout_input(data_point), f"{data_dir}/dataset.jsonl", True)]

        # The final 2 arguments to run_infer.sh and the user prompt template paths
        # are different between the swe_bench and multi_swe_bench scripts.
        if self.cfg.multilingual and self.cfg.swe_zero_container is None:
            benchmark_name = "multi_swe_bench"
            extra_args = (
                f" {data_dir}/dataset.jsonl "  # dataset file
                f" {data_point['language']} "  # language
            )
            prompt_files = ["evaluation/benchmarks/multi_swe_bench/prompts/swe_default.j2"]
        else:
            benchmark_name = "swe_bench"
            extra_args = (
                f" {data_dir} "  # dataset folder
                f" train "  # dataset split (always "train" for local datasets)
            )
            prompt_files = [
                "evaluation/benchmarks/swe_bench/prompts/swe_default.j2",
                "evaluation/benchmarks/swe_bench/prompts/swe_gpt4.j2",
            ]

        instruction_template = self._get_openhands_instruction_template()
        instruction_template_setup = ""
        if instruction_template is not None:
            # Entirely replace the user prompt template with the custom one, if present
            extra_mounts.append((instruction_template, "/openhands_instruction.j2", True))
            instruction_template_setup = "".join(
                f"cp /openhands_instruction.j2 {prompt_file} && " for prompt_file in prompt_files
            )
        # Append extra instructions to the user prompt template
        instruction_template_setup += (
            f"printf '\\n%s\\n' {shlex.quote(extra_instructions)} | tee -a {' '.join(prompt_files)} >/dev/null && "
        )
        committed_patch_path = f"/trajectories_mount/trajectories/{data_point['instance_id']}/committed.model.patch"

        def build_openhands_command(api_base):
            config["llm"]["model"]["base_url"] = api_base
            config_str = tomlkit.dumps(config)
            committed_patch_collect = ""
            if self._uses_committed_patch_collection(data_point):
                _, patch_collect = self._build_agent_patch_commands(data_point, committed_patch_path)
                committed_patch_collect = f" && {patch_collect}"
            return (
                # make sure /workspace isn't mounted as a safety precaution
                # (mounting it in the nemo-skills cluster config is ok, just not inside of apptainer specifically)
                "if awk '{print $2}' /proc/mounts | grep -qE '^/workspace(/|$)'; then "
                "    echo 'Exiting because /workspace is mounted.' && "
                "    echo 'Please make sure /workspace is not mounted inside of Apptainer before running OpenHands.' && "
                "    echo 'This is because OpenHands DELETES EVERYTHING in the /workspace folder if it exists.' && "
                "    exit 1; "
                "fi && "
                # copy installed repo, uv, tmux & jq dirs from /root_mount
                "cp -r /root_mount/OpenHands /root && "
                "cp -r /root_mount/uv /root && "
                "cp -r /root_mount/tmux /root && "
                "cp -r /root_mount/jq /root && "
                "cd /root/OpenHands && "
                f"{instruction_template_setup}"
                # make soft links to poetry, tmux & jq in /usr/local/bin, so OpenHands can run them from the command line
                "ln -sf /root/uv/tool-bin/poetry /usr/local/bin/poetry && "
                "ln -sf /root/tmux/tmux /usr/local/bin/tmux && "
                "ln -sf /root/jq/jq /usr/local/bin/jq && "
                # activate openhands venv
                "source /root/OpenHands/.venv/bin/activate && "
                # set up config files
                f"echo {shlex.quote(config_str)} >config.toml && "
                f"echo \"selected_ids = ['{data_point['instance_id']}']\" >evaluation/benchmarks/{benchmark_name}/config.toml && "
                # set local runtime & force verbose logs
                "export RUNTIME=local && "
                "export LOG_ALL_EVENTS=true && "
                "export LOG_LEVEL=DEBUG && "
                # run the agent
                f"./evaluation/benchmarks/{benchmark_name}/scripts/run_infer.sh "
                f"    llm.model "  # name of llm config section in config.toml
                f"    HEAD "  # openhands commit (HEAD = stay in the currently checked out commit)
                f"    CodeActAgent "  # agent
                f"    1 "  # number of instances
                f"    {self.cfg.agent_max_turns} "  # max agent iterations
                f"    1 "  # number of workers
                f"    {extra_args} && "  # extra args (different depending on benchmark_name)
                # move outputs to the mounted directory
                f"mkdir -p /trajectories_mount/trajectories/{data_point['instance_id']} && "
                f"cp -r evaluation/evaluation_outputs/outputs/*/*/*/* /trajectories_mount/trajectories/{data_point['instance_id']}"
                f"{committed_patch_collect}"
            )

        # Execute OpenHands command
        search_path = os.path.join(self.output_dir, "trajectories", data_point["instance_id"], "output.jsonl")
        out_file = await self._execute_agent_command_with_capture(
            data_point,
            build_openhands_command,
            search_path,
            extra_mounts=extra_mounts,
        )

        with open(out_file, "r") as f:
            out_dict = json.loads(f.read().strip())

        if self._uses_committed_patch_collection(data_point):
            patch_path = self.output_dir / "trajectories" / data_point["instance_id"] / "committed.model.patch"
            patch = patch_path.read_text()
        else:
            patch = out_dict["test_result"]["git_patch"]
        if not patch:
            patch = None
        elif not patch.endswith("\n"):
            patch += "\n"

        # Create file in the SWE-bench evaluation format
        pred_file = out_file.replace("output.jsonl", "output_for_eval.jsonl")
        with open(pred_file, "w") as f:
            f.write(
                json.dumps(
                    {
                        "model_name_or_path": out_dict["metadata"]["llm_config"]["model"],
                        "instance_id": out_dict["instance_id"],
                        "model_patch": patch,
                    }
                )
            )
        return pred_file

    def _get_agent_problem_statement(self, data_point: dict) -> str:
        """Return the benchmark problem passed to direct-prompt agent harnesses."""
        return data_point["problem_statement"]

    def _get_openhands_instruction_template(self) -> str | None:
        """Return an optional replacement for OpenHands' user instruction template."""
        return None

    async def _execute_agent_command_with_capture(
        self,
        data_point,
        command_builder,
        expected_file_pattern,
        *,
        served_model_name=None,
        request_transform=None,
        extra_mounts=(),
        unix_socket=None,
        extra_apptainer_args="",
    ):
        """Run an agent command through a proxy that saves its first LLM request."""
        capture_file = self.output_dir / "trajectories" / data_point["instance_id"] / "first-llm-request.json"
        all_requests_dir = capture_file.parent / "llm-requests" if self.cfg.capture_all_llm_requests else None
        for legacy_prompt_file in ("system-prompt.md", "user-prompt.md"):
            (capture_file.parent / legacy_prompt_file).unlink(missing_ok=True)
        async with capture_first_llm_request(
            self.api_base,
            capture_file,
            served_model_name=served_model_name,
            request_transform=request_transform,
            all_requests_dir=all_requests_dir,
            unix_socket=unix_socket,
            host=self.cfg.opensandbox_proxy_host
            if getattr(self, "opensandbox_executor", None) is not None
            else "127.0.0.1",
        ) as proxy_api_base:
            return await self._execute_container_command(
                data_point,
                command_builder(proxy_api_base),
                expected_file_pattern,
                mode="agent",
                extra_apptainer_args=extra_apptainer_args,
                extra_mounts=extra_mounts,
            )

    async def _run_opencode(self, data_point):
        """
        Runs OpenCode on one instance.
        Returns the absolute (not mounted) path to a .jsonl file in the SWE-bench evaluation format.
        """
        if self.cfg.agent_config is None:
            self.cfg.agent_config = "eval/swe-bench/opencode/default"

        with open(get_config_path(self.cfg.agent_config, config_extension="json"), "r") as f:
            agent_config = json.load(f)
        extra_instructions = self._get_extra_instructions(data_point)

        output_token_max = (
            self.cfg.inference.tokens_to_generate
            if self.cfg.inference.tokens_to_generate is not None
            else OPENCODE_DEFAULT_OUTPUT_TOKEN_MAX
        )
        if self.cfg.opencode_context_window <= 0:
            raise ValueError("opencode_context_window must be greater than zero.")
        if output_token_max > self.cfg.opencode_context_window:
            raise ValueError(
                f"OpenCode output-token limit ({output_token_max}) cannot exceed its context window "
                f"({self.cfg.opencode_context_window})."
            )
        instruction = build_direct_agent_user_prompt(self._get_agent_problem_statement(data_point), extra_instructions)
        instance_id = data_point["instance_id"]
        # OpenCode splits --model on the first '/', so nemo/<model> keeps slashes in the model id.
        model_arg = f"{OPENCODE_PROVIDER_ID}/{self.cfg.server.model}"
        trajectory_dir = f"/trajectories_mount/trajectories/{instance_id}"
        # OpenCode's JSONL stream contains the root session ID. Node is guaranteed to be
        # available here because it is also used to install and run OpenCode.
        session_id_script = (
            "const fs=require('fs');"
            "for(const line of fs.readFileSync(process.argv[1],'utf8').split(/\\r?\\n/)){"
            "try{const event=JSON.parse(line);"
            "if(event.sessionID){process.stdout.write(event.sessionID);break;}}catch{}}"
        )

        def build_opencode_command(proxy_api_base):
            opencode_config = build_opencode_config(
                agent_config=agent_config,
                api_base=proxy_api_base,
                model=self.cfg.server.model,
                context_window=self.cfg.opencode_context_window,
                temperature=self.cfg.inference.temperature,
                top_p=self.cfg.inference.top_p,
                top_k=self.cfg.inference.top_k,
                extra_body=OmegaConf.to_container(self.cfg.inference.extra_body, resolve=True),
                agent_max_turns=self.cfg.agent_max_turns,
                tokens_to_generate=output_token_max,
            )
            config_json = json.dumps(opencode_config)
            patch_setup, patch_collect = self._build_agent_patch_commands(data_point, f"{trajectory_dir}/model.patch")
            return (
                # Activate the task env first so the opencode/node dirs added below stay ahead of it on PATH.
                f"{build_task_env_activation_command()} && "
                "export PATH=/root_mount/opencode/bin:/root_mount/node/bin:$PATH && "
                "if [ -f /root_mount/opencode/.musl ]; then "
                '    case "$(uname -m)" in '
                "        aarch64|arm64) "
                "            export OPENCODE_LOADER=/root_mount/opencode/lib/ld-musl-aarch64.so.1 ;; "
                "        *) export OPENCODE_LOADER=/root_mount/opencode/lib/ld-musl-x86_64.so.1 ;; "
                "    esac && "
                "    opencode() { "
                '        "$OPENCODE_LOADER" --library-path /root_mount/opencode/lib '
                '            /root_mount/opencode/bin/opencode-native "$@"; '
                "    }; "
                "fi && "
                "export HOME=/root && "
                "export XDG_CONFIG_HOME=/root/.config && "
                "export OPENCODE_DISABLE_AUTOUPDATE=1 && "
                "export OPENCODE_DISABLE_MODELS_FETCH=1 && "
                "export OPENCODE_PURE=1 && "
                "export OPENCODE_FAKE_VCS=git && "
                f"export OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX={output_token_max} && "
                "export OPENAI_API_KEY=EMPTY && "
                f"export OPENAI_BASE_URL={shlex.quote(proxy_api_base)} && "
                "mkdir -p /root/.config/opencode && "
                f"echo {shlex.quote(config_json)} >/root/.config/opencode/opencode.json && "
                "cd /testbed && "
                "git config --global --add safe.directory /testbed && "
                "git config --global user.email opencode@nemo-skills.local && "
                "git config --global user.name OpenCode && "
                f"TRAJECTORY_DIR={shlex.quote(trajectory_dir)} && "
                'mkdir -p "$TRAJECTORY_DIR" && '
                f"{patch_setup} && "
                f"opencode --model={shlex.quote(model_arg)} run --format=json "
                f"--thinking --dangerously-skip-permissions -- {shlex.quote(instruction)} "
                '</dev/null >"$TRAJECTORY_DIR/opencode.txt" 2>"$TRAJECTORY_DIR/opencode.stderr.log" && '
                f'SESSION_ID=$(node -e {shlex.quote(session_id_script)} "$TRAJECTORY_DIR/opencode.txt") && '
                'if [ -n "$SESSION_ID" ]; then '
                '    if opencode export "$SESSION_ID" >"$TRAJECTORY_DIR/opencode-session.json.tmp" '
                '        2>>"$TRAJECTORY_DIR/opencode.stderr.log"; then '
                '        mv "$TRAJECTORY_DIR/opencode-session.json.tmp" "$TRAJECTORY_DIR/opencode-session.json"; '
                "    else "
                '        rm -f "$TRAJECTORY_DIR/opencode-session.json.tmp"; '
                '        echo "Warning: failed to export OpenCode session $SESSION_ID" '
                '            >>"$TRAJECTORY_DIR/opencode.stderr.log"; '
                "    fi; "
                "else "
                '    echo "Warning: no OpenCode session ID found in stdout" '
                '        >>"$TRAJECTORY_DIR/opencode.stderr.log"; '
                "fi && "
                f"{patch_collect}"
            )

        search_path = os.path.join(self.output_dir, "trajectories", instance_id, "model.patch")
        patch_file = await self._execute_agent_command_with_capture(
            data_point,
            build_opencode_command,
            search_path,
        )

        with open(patch_file, "r") as f:
            patch = f.read()
        if not patch.strip():
            patch = None
        elif not patch.endswith("\n"):
            patch += "\n"

        session_file = os.path.join(self.output_dir, "trajectories", instance_id, "opencode-session.json")
        if os.path.exists(session_file):
            try:
                with open(session_file, "r") as f:
                    session = json.load(f)
                trajectory = convert_opencode_session_to_atif(
                    session,
                    model_name=self.cfg.server.model,
                    agent_version=self.cfg.agent_framework_commit,
                )
                if trajectory is not None:
                    trajectory_file = os.path.join(self.output_dir, "trajectories", instance_id, "trajectory.json")
                    with open(trajectory_file, "w") as f:
                        json.dump(trajectory, f, indent=2)
                        f.write("\n")
            except (OSError, TypeError, ValueError, json.JSONDecodeError):
                LOG.exception("Failed to convert OpenCode session export for %s to ATIF.", instance_id)
        else:
            LOG.warning("OpenCode did not produce a native session export for %s.", instance_id)

        pred_file = os.path.join(self.output_dir, "trajectories", instance_id, "output_for_eval.jsonl")
        with open(pred_file, "w") as f:
            f.write(
                json.dumps(
                    {
                        "model_name_or_path": self.cfg.server.model,
                        "instance_id": instance_id,
                        "model_patch": patch,
                    }
                )
            )
        return pred_file

    async def _run_claude_code(self, data_point):
        """Run Claude Code and return a prediction in the SWE-bench evaluation format."""
        if self.cfg.agent_config is None:
            self.cfg.agent_config = "eval/swe-bench/claude-code/default"

        with open(get_config_path(self.cfg.agent_config, config_extension="json"), "r") as f:
            agent_config = json.load(f)
        extra_instructions = self._get_extra_instructions(data_point)

        served_model_name = self.cfg.claude_code_model or self.cfg.server.model
        claude_model_name = served_model_name.replace("/", "__")

        instruction = build_direct_agent_user_prompt(self._get_agent_problem_statement(data_point), extra_instructions)
        instance_id = data_point["instance_id"]
        trajectory_dir = f"/trajectories_mount/trajectories/{instance_id}"
        extra_body = OmegaConf.to_container(self.cfg.inference.extra_body, resolve=True)
        chat_template_kwargs = extra_body.get("chat_template_kwargs", {})
        if not isinstance(chat_template_kwargs, dict):
            raise ValueError("inference.extra_body.chat_template_kwargs must be a dictionary.")
        disable_thinking = chat_template_kwargs.get("enable_thinking") is False
        effort = self.cfg.claude_code_effort or chat_template_kwargs.get("reasoning_effort")

        def build_claude_code_command(proxy_api_base):
            settings = build_claude_code_settings(
                agent_config,
                api_base=proxy_api_base,
                model=claude_model_name,
                context_window=self.cfg.claude_code_context_window,
                tokens_to_generate=self.cfg.inference.tokens_to_generate,
                effort=effort,
                disable_thinking=disable_thinking,
            )
            settings_json = json.dumps(settings)
            patch_setup, patch_collect = self._build_agent_patch_commands(data_point, f"{trajectory_dir}/model.patch")
            return (
                # Activate the task env first so the claude-code/node dirs added below stay ahead of it on PATH.
                f"{build_task_env_activation_command()} && "
                "export PATH=/root_mount/claude-code/bin:/root_mount/node/bin:$PATH && "
                "export HOME=/root && "
                "mkdir -p /root/.claude && "
                f"printf %s {shlex.quote(settings_json)} >/root/.claude/settings.json && "
                "cd /testbed && "
                "git config --global --add safe.directory /testbed && "
                "git config --global user.email claude-code@nemo-skills.local && "
                "git config --global user.name 'Claude Code' && "
                f"TRAJECTORY_DIR={shlex.quote(trajectory_dir)} && "
                'mkdir -p "$TRAJECTORY_DIR" && '
                f"{patch_setup} && "
                "{ set +e; "
                f"claude --bare -p {shlex.quote(instruction)} "
                f"--model {shlex.quote(claude_model_name)} "
                f"--settings /root/.claude/settings.json "
                f"--tools {shlex.quote(CLAUDE_CODE_ALLOWED_TOOLS)} "
                f"--allowedTools {shlex.quote(CLAUDE_CODE_ALLOWED_TOOLS)} "
                "--permission-mode dontAsk "
                "--permission-prompts none "
                "--output-format stream-json "
                "--verbose "
                f"--max-turns {self.cfg.agent_max_turns} "
                "--no-session-persistence "
                '</dev/null >"$TRAJECTORY_DIR/claude-code.jsonl" '
                '2>"$TRAJECTORY_DIR/claude-code.stderr.log"; '
                "CLAUDE_EXIT_CODE=$?; "
                "set -e; "
                'printf "%s\\n" "$CLAUDE_EXIT_CODE" >"$TRAJECTORY_DIR/claude-code.exit-code"; '
                f"{patch_collect}; }}"
            )

        search_path = os.path.join(self.output_dir, "trajectories", instance_id, "model.patch")
        request_transform = None
        if chat_template_kwargs:
            request_transform = partial(transform_claude_code_request, chat_template_kwargs=chat_template_kwargs)
        patch_file = await self._execute_agent_command_with_capture(
            data_point,
            build_claude_code_command,
            search_path,
            served_model_name=served_model_name,
            request_transform=request_transform,
        )

        with open(patch_file, "r") as f:
            patch = f.read()
        if not patch.strip():
            patch = None
        elif not patch.endswith("\n"):
            patch += "\n"

        exit_code_file = os.path.join(self.output_dir, "trajectories", instance_id, "claude-code.exit-code")
        with open(exit_code_file, "r") as f:
            claude_exit_code = int(f.read().strip())
        if claude_exit_code != 0:
            if patch is None:
                raise ValueError(
                    f"Claude Code exited with code {claude_exit_code} and did not produce a patch for {instance_id}."
                )
            LOG.warning(
                "Claude Code exited with code %d for %s; preserving and evaluating its partial patch.",
                claude_exit_code,
                instance_id,
            )

        stream_file = os.path.join(self.output_dir, "trajectories", instance_id, "claude-code.jsonl")
        if os.path.exists(stream_file):
            try:
                with open(stream_file, "r") as f:
                    events = [json.loads(line) for line in f if line.strip()]
                trajectory = convert_claude_code_stream_to_atif(
                    events,
                    model_name=served_model_name,
                    agent_version=self.cfg.agent_framework_commit,
                    initial_prompt=instruction,
                )
                if trajectory is not None:
                    trajectory_file = os.path.join(self.output_dir, "trajectories", instance_id, "trajectory.json")
                    with open(trajectory_file, "w") as f:
                        json.dump(trajectory, f, indent=2)
                        f.write("\n")
            except (OSError, TypeError, ValueError, json.JSONDecodeError):
                LOG.exception("Failed to convert Claude Code stream for %s to ATIF.", instance_id)

        pred_file = os.path.join(self.output_dir, "trajectories", instance_id, "output_for_eval.jsonl")
        with open(pred_file, "w") as f:
            f.write(
                json.dumps(
                    {
                        "model_name_or_path": self.cfg.server.model,
                        "instance_id": instance_id,
                        "model_patch": patch,
                    }
                )
            )
        return pred_file

    async def _get_gold_patch(self, data_point):
        """
        Saves the gold patch (ground truth solution) as a .jsonl file in the SWE-bench evaluation format.
        Returns the path to that file.
        """
        (self.output_dir / "gold_patches").mkdir(parents=True, exist_ok=True)
        out_file = self.output_dir / "gold_patches" / f"{data_point['instance_id']}.jsonl"
        with open(out_file, "w") as f:
            f.write(
                json.dumps(
                    {
                        "model_name_or_path": "gold_patch",
                        "instance_id": data_point["instance_id"],
                        "model_patch": data_point["patch"],
                    }
                )
            )
        return str(out_file)

    def _load_model_patches(self) -> dict[str, dict]:
        """Load pre-generated patches from direct SWE-bench or NeMo-Skills JSONL output."""
        model_patch_file = self.cfg.model_patch_file
        if not model_patch_file:
            raise ValueError("++model_patch_file is required when ++agent_framework=model_patch")

        patches = {}
        with open(model_patch_file) as f:
            for line_number, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON on line {line_number} of {model_patch_file}") from exc

                patch_record = row.get("swe-bench-outputs", row)
                if not isinstance(patch_record, dict):
                    raise ValueError(
                        f"Expected an object with instance_id and model_patch on line {line_number} "
                        f"of {model_patch_file}"
                    )
                instance_id = patch_record.get("instance_id") or row.get("instance_id")
                if not instance_id or "model_patch" not in patch_record:
                    raise ValueError(f"Missing instance_id or model_patch on line {line_number} of {model_patch_file}")
                if instance_id in patches:
                    raise ValueError(f"Duplicate instance_id {instance_id!r} in {model_patch_file}")
                patches[str(instance_id)] = patch_record
        return patches

    async def _get_model_patch(self, data_point):
        """Save a pre-generated model patch in the format consumed by evaluation."""
        if not hasattr(self, "_model_patches"):
            self._model_patches = self._load_model_patches()

        instance_id = str(data_point["instance_id"])
        if instance_id not in self._model_patches:
            raise ValueError(f"No model patch found for instance_id {instance_id!r} in {self.cfg.model_patch_file}")

        patch_record = self._model_patches[instance_id]
        output = {
            "model_name_or_path": patch_record.get("model_name_or_path", "model_patch"),
            "instance_id": instance_id,
            "model_patch": patch_record["model_patch"],
        }
        output_dir = self.output_dir / "model_patches"
        output_dir.mkdir(parents=True, exist_ok=True)
        out_file = output_dir / f"{instance_id}.jsonl"
        out_file.write_text(json.dumps(output))
        return str(out_file)

    @staticmethod
    def _add_test_pass_ratios(report, data_point):
        """Add f2p_pass_ratio / p2p_pass_ratio to a SWE-rebench-V2 report.

        The harness reports the F2P tests that passed (from_fail_to_pass) and the P2P tests that
        regressed (failed_from_pass_to_pass). Instances without an applied patch get 0.0 for both.
        """
        f2p_total = len(data_point.get("FAIL_TO_PASS") or [])
        p2p_total = len(data_point.get("PASS_TO_PASS") or [])
        if report.get("patch_exists") is not True or report.get("patch_successfully_applied") is not True:
            report["f2p_pass_ratio"] = 0.0
            report["p2p_pass_ratio"] = 0.0
            return
        f2p_passed = len(report.get("from_fail_to_pass") or [])
        p2p_failed = len(report.get("failed_from_pass_to_pass") or [])
        report["f2p_pass_ratio"] = min(f2p_passed / f2p_total, 1.0) if f2p_total else 1.0
        report["p2p_pass_ratio"] = max(1.0 - p2p_failed / p2p_total, 0.0) if p2p_total else 1.0

    async def process_single_datapoint(self, data_point, data, prompt_format=None):
        """Will do all necessary generations to get a single answer for the data point."""

        # Run the agent rollout.
        # The semaphore ensures that no more than max_concurrent_requests rollouts are running at the same time.
        async with self.rollout_semaphore:
            pred_file = await self._run_agent(data_point)

        pred_mounted_path = f"/predictions_mount/{Path(pred_file).name}"
        with open(pred_file, "r") as f:
            trajectory_dict = json.loads(f.read())

        # Check if the trajectory has an empty patch before running evaluation
        has_patch = trajectory_dict["model_patch"] is not None

        if not has_patch:
            report_json = {
                data_point["instance_id"]: {
                    "resolved": False,
                    "patch_exists": False,
                    "patch_successfully_applied": False,
                }
            }
        elif not self.cfg.evaluate:
            report_json = {
                data_point["instance_id"]: {
                    "resolved": None,
                    "patch_exists": True,
                    "patch_successfully_applied": None,
                }
            }
        else:
            tests_timeout = min(
                self.cfg.swebench_tests_timeout,
                VERIFIER_TEST_TIMEOUT_OVERRIDES.get(
                    data_point["instance_id"],
                    self.cfg.swebench_tests_timeout,
                ),
            )

            # Run full evaluation with streaming output
            if self.cfg.dataset_type == SupportedDatasetTypes.swe_bench_pro:
                swe_bench_cmd = (
                    # copy installed repo & uv dir from /root_mount
                    "cp -r /root_mount/SWE-bench /root && "
                    "cp -r /root_mount/uv /root && "
                    "cd /root/SWE-bench && "
                    # run the evaluation with streaming output
                    f"/root/SWE-bench/venv/bin/python -m swebench.harness.run_local_evaluation "
                    f"    --raw_sample_path /input_mount/{Path(self.cfg.input_file).name} "
                    f"    --patch_path {pred_mounted_path} "
                    f"    --output_dir eval-outputs "
                    f"    --scripts_dir /root/SWE-bench/run_scripts && "
                    f"mkdir -p /trajectories_mount/eval-outputs/results && "
                    f"cp -r eval-outputs/*/{data_point['instance_id']} /trajectories_mount/eval-outputs/results/"
                )
            elif self.cfg.dataset_type == SupportedDatasetTypes.swe_rebench_v2:
                swe_bench_cmd = (
                    # copy installed repo & uv dir from /root_mount
                    "cp -r /root_mount/SWE-bench /root && "
                    "cp -r /root_mount/uv /root && "
                    "cd /root/SWE-bench && "
                    # run the evaluation with streaming output
                    f"/root/SWE-bench/venv/bin/python scripts/local_eval.py "
                    f"    --json /input_mount/{Path(self.cfg.input_file).name} "
                    f"    --patches {pred_mounted_path} "
                    f"    --instance-ids {data_point['instance_id']} "
                    f"    --report-json logs/report.json && "
                    f"mkdir -p /trajectories_mount/eval-outputs/results/{data_point['instance_id']} && "
                    f"cp logs/* /trajectories_mount/eval-outputs/results/{data_point['instance_id']}"
                )
            else:
                swe_bench_cmd = (
                    # copy installed repo & uv dir from /root_mount
                    "cp -r /root_mount/SWE-bench /root && "
                    "cp -r /root_mount/uv /root && "
                    "cd /root/SWE-bench && "
                    # run the evaluation with streaming output
                    f"/root/SWE-bench/venv/bin/python -m swebench.harness.run_local_evaluation "
                    f"    --predictions_path {pred_mounted_path} "
                    f"    --instance_ids {data_point['instance_id']} "
                    f"    --run_id eval-outputs "
                    f"    --timeout {tests_timeout} "
                    f"    --dataset_name /input_mount/{Path(self.cfg.input_file).name} && "
                    f"mkdir -p /trajectories_mount/eval-outputs/results && "
                    f"cp -r logs/run_evaluation/eval-outputs/*/{data_point['instance_id']} /trajectories_mount/eval-outputs/results/"
                )

            # Execute the SWE-bench evaluation command. For all 3 harnesses, we copy output files to this exact path.
            search_path = os.path.join(
                self.output_dir, "eval-outputs", "results", data_point["instance_id"], "report.json"
            )
            # TODO: should we fail on errors here? Seems that json isn't always generated
            try:
                async with self.eval_semaphore:
                    report_file = await self._execute_container_command(
                        data_point,
                        swe_bench_cmd,
                        search_path,
                        mode="eval",
                        timeout=tests_timeout + 120,
                        extra_mounts=[(pred_file, pred_mounted_path, True)],
                    )
            except (ValueError, RuntimeError):
                LOG.error("Failed to execute SWE-bench evaluation command for %s", data_point["instance_id"])
                report_json = {
                    data_point["instance_id"]: {
                        "resolved": False,
                        "patch_exists": True,
                        "patch_successfully_applied": False,
                    }
                }
                report_file = None

            if report_file is not None:
                with open(report_file, "r") as f:
                    report_json = json.loads(f.read().strip())

        if self.cfg.dataset_type == SupportedDatasetTypes.swe_rebench_v2:
            self._add_test_pass_ratios(report_json[data_point["instance_id"]], data_point)

        output_dict = {
            "swe-bench-metrics": report_json[data_point["instance_id"]],
            "swe-bench-outputs": trajectory_dict,
            "generation": "",  # required TODO: we should fix this
        }

        return output_dict


GENERATION_TASK_CLASS = SweBenchGenerationTask


# Update the hydra main to use the class method
@hydra.main(version_base=None, config_name="base_swebench_generation_config")
def swebench_generation(cfg: SweBenchGenerationConfig):
    cfg = SweBenchGenerationConfig(_init_nested=True, **cfg)
    LOG.info("Config used: %s", cfg)

    task = SweBenchGenerationTask(cfg)
    task.generate()


HELP_MESSAGE = get_help_message(
    SweBenchGenerationConfig,
    server_params=server_params(),
)

if __name__ == "__main__":
    if "--help" in sys.argv or "-h" in sys.argv:
        print(HELP_MESSAGE)
    else:
        setup_logging()
        swebench_generation()
