# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.

# settings that define how evaluation should be done by default (all can be changed from cmdline)
GENERATION_ARGS = "++prompt_config=generic/default ++eval_type=ccc"
METRICS_TYPE = "ccc"

# evaluation ran generated code in the code-execution sandbox, which has been removed:
# `ns eval` stops with a pointer to NeMo-Gym
REQUIRES_SANDBOX = True
