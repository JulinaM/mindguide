#!/usr/bin/env bash
# Sourced by every SLURM job and setup script. Sets paths and activates the env.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$REPO_ROOT/hpc/cluster.env" ]]; then
  # shellcheck disable=SC1091
  source "$REPO_ROOT/hpc/cluster.env"
fi
MG_WORKDIR="${MG_WORKDIR:-${SCRATCH:-$HOME}/mindguide_work}"
export HF_HOME="$MG_WORKDIR/hf_cache"
export MG_VENV="$MG_WORKDIR/${MG_VENV_NAME:-venv}"
export TOKENIZERS_PARALLELISM=false
if [[ "${MG_VENV_NAME:-venv}" == "venv-vllm" ]]; then
  # FlashInfer JIT-compiles its top-k/top-p sampler at startup and picks up the cluster's older nvcc, which fails
  # ("nvcc fatal: Unknown option '--compress-mode=size'"). Use vLLM's PyTorch/Triton sampler instead; benchmarks
  # are greedy, so this does not change the numbers.
  export VLLM_USE_FLASHINFER_SAMPLER=0
fi
mkdir -p "$HF_HOME" "$REPO_ROOT/logs"

if [[ -n "${MG_MODULES:-}" ]] && command -v module >/dev/null 2>&1; then
  # shellcheck disable=SC2086
  module load $MG_MODULES
fi
if [[ -d "$MG_VENV" ]]; then
  # shellcheck disable=SC1091
  source "$MG_VENV/bin/activate"
fi
cd "$REPO_ROOT"
