#!/usr/bin/env bash
#SBATCH --job-name=mg-bench-vllm
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# In-process vLLM benchmarks (offline engine): bf16 and AWQ 4-bit.
export MG_VENV_NAME=venv-vllm
source "$SLURM_SUBMIT_DIR/hpc/common.sh"
for cfg in ${CONFIGS:-vllm_bf16 vllm_awq}; do
  python -m mindguide.bench.benchmark --config configs/inference/$cfg.yaml || echo "FAILED $cfg"
done
