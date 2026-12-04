# Math (formal language)

!!! warning "Lean 4 evaluation has moved to NeMo-Gym"

    NeMo-Skills checked Lean 4 proofs in the code-execution sandbox, which has been removed.
    The benchmarks below can still be prepared with `ns prepare_data`, but `ns eval` stops with an error for them,
    as do the `lean4-proof` evaluator and the Lean 4 prover and autoformalization scripts.
    Please run formal-math evaluation in [NeMo-Gym](https://github.com/NVIDIA-NeMo/Gym).

## Benchmarks

### minif2f

- Benchmark is defined in [`nemo_skills/dataset/minif2f/__init__.py`](https://github.com/NVIDIA-NeMo/Skills/blob/main/nemo_skills/dataset/minif2f/__init__.py)
- Original benchmark source is [here](https://github.com/openai/miniF2F).

### mobench

- Benchmark is defined in [`nemo_skills/dataset/mobench/__init__.py`](https://github.com/NVIDIA-NeMo/Skills/blob/main/nemo_skills/dataset/mobench/__init__.py)
- Original benchmark source is [here](https://github.com/Goedel-LM/Goedel-Prover-V2).

### putnam-bench

- Benchmark is defined in [`nemo_skills/dataset/putnam-bench/__init__.py`](https://github.com/NVIDIA-NeMo/Skills/blob/main/nemo_skills/dataset/putnam-bench/__init__.py)
- Original benchmark source is [here](https://github.com/trishullab/PutnamBench).

### proofnet

- Benchmark is defined in [`nemo_skills/dataset/proofnet/__init__.py`](https://github.com/NVIDIA-NeMo/Skills/blob/main/nemo_skills/dataset/proofnet/__init__.py)
- Original benchmark source is [here](https://github.com/zhangir-azerbayev/ProofNet).
