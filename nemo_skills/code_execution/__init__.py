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

from nemo_skills.code_execution.utils import extract_code_output, extract_code_to_execute, format_code_output

SANDBOX_REMOVED_MESSAGE = (
    "The NeMo-Skills code-execution sandbox has been removed, and NeMo-Skills is deprecated and will be archived "
    "soon. Use NeMo-Gym for code execution, the Python tool, Lean4 proofs and benchmarks that run generated code "
    "(such as ioi, icpc, ccc, scicode, minif2f): https://github.com/NVIDIA-NeMo/Gym"
)
