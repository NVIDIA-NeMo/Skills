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

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

from openai import APIConnectionError
from requests.exceptions import ConnectionError

from nemo_skills.inference.model import get_model
from nemo_skills.prompt.utils import Prompt, get_prompt

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------


@dataclass
class AppConfig:
    """Immutable application-wide configuration."""

    # Server / backend
    host: str = "localhost"
    server_type: str = "vllm"  # "vllm", "sglang", "openai"
    ssh_server: str | None = None
    ssh_key_path: str | None = None

    # Prompt configuration
    base_prompt_config: str = "generic/math"
    tokenizer: str = "nvidia/OpenMath-Nemotron-14B"

    # If model supports multiturn conversations
    support_multiturn: bool = True
    # Key name used in prompts config for the user's message
    chat_input_key: str = "problem"
    # Path to the model config to get model name
    model_config_path: str | None = None

    def __post_init__(self):
        if not self.model_config_path:
            return

        cfg_path = Path(self.model_config_path)
        if not cfg_path.is_file():
            logger.warning("Model config path '%s' does not exist.", cfg_path)
            return

        model_name: str | None = None
        try:
            with cfg_path.open("r", encoding="utf-8") as fp:
                model_cfg = json.load(fp)
                model_name = model_cfg.get("_name_or_path")
        except Exception as e:  # noqa: BLE001
            logger.warning("Could not parse model config JSON '%s': %s", cfg_path, e)

        if not model_name:
            logger.warning("Could not find '_name_or_path' in model config '%s'.", cfg_path)
            return

        # OpenMath-Nemotron models (including the Kaggle one) do not support multiturn conversations.
        if re.fullmatch(r"nvidia/OpenMath-Nemotron-\d+\.?\d?B(-Kaggle)?", model_name):
            logger.info("Detected %s model - applying model-specific overrides.", model_name)
            self.support_multiturn = False


# -----------------------------------------------------------------------------
# Prompt handling
# -----------------------------------------------------------------------------


class PromptManager:
    """Loads and caches prompt."""

    def __init__(self, cfg: AppConfig):
        self._cfg = cfg
        self._cache: Dict[str, Prompt] = {}

    def get(self, prompt_config_override: str | None = None) -> Prompt:
        """Initialize and cache the requested prompt object."""
        if prompt_config_override:
            # When using override, always load fresh (don't cache overrides)
            logger.debug("Loading prompt config override: %s", prompt_config_override)
            prompt = get_prompt(prompt_config=prompt_config_override, tokenizer=self._cfg.tokenizer)
            return prompt

        path = self._cfg.base_prompt_config
        if path in self._cache:
            return self._cache[path]

        logger.debug("Loading prompt config: %s", path)
        prompt = get_prompt(prompt_config=path, tokenizer=self._cfg.tokenizer)
        self._cache[path] = prompt
        return prompt


# -----------------------------------------------------------------------------
# Model loader
# -----------------------------------------------------------------------------


class ModelLoader:
    """Responsible for fetching / caching the model handle."""

    def __init__(self, cfg: AppConfig):
        self._cfg = cfg
        self._generic_llm: Any | None = None

    @property
    def generic_llm(self) -> Any | None:  # noqa: D401
        return self._generic_llm

    @property
    def cfg(self):  # noqa: D401
        return self._cfg

    def load_generic(self) -> Tuple[bool, str]:
        """Attempt to load the generic/inference-only model."""
        if self._generic_llm:
            return True, "already-loaded"

        logger.info("Loading GENERIC LLM (%s, host=%s)…", self._cfg.server_type, self._cfg.host)
        try:
            self._generic_llm = get_model(
                server_type=self._cfg.server_type,
                host=self._cfg.host,
                ssh_server=self._cfg.ssh_server,
                ssh_key_path=self._cfg.ssh_key_path,
            )
            logger.info("Generic model loaded.")
            return True, "success"
        except (ConnectionError, APIConnectionError) as e:
            logger.error("Connection error loading generic model: %s", e)
            return False, str(e)
        except Exception as e:  # noqa: BLE001
            logger.exception("Unexpected error loading generic model")
            return False, str(e)
