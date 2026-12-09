#!/usr/bin/env bash
#SBATCH --job-name=mg-bench-vllm
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# In-process vLLM benchmarks (offline engine): bf16, GPTQ 8-bit and AWQ 4-bit.
# CONFIGS picks configs; BENCH_ARGS=--quick for a dry run.
export MG_VENV_NAME=venv-vllm
source "$SLURM_SUBMIT_DIR/hpc/common.sh"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
[[ -f data/bench/prompts.json ]] || python -m mindguide.bench.prompts
OUT=reports/phase2; [[ "${BENCH_ARGS:-}" == *--quick* ]] && OUT=reports/phase2/smoke
for cfg in ${CONFIGS:-vllm_bf16 vllm_gptq_int8 vllm_awq}; do
  LOG=logs/vllm-$cfg-$SLURM_JOB_ID.log
  # tee keeps vLLM's startup log, which holds the real weights / KV-cache memory split
  if python -m mindguide.bench.benchmark --config configs/inference/$cfg.yaml ${BENCH_ARGS:-} 2>&1 | tee "$LOG"; then
    python -m mindguide.bench.vllm_mem --log "$LOG" --into "$OUT/$cfg.json" || echo "no memory info for $cfg"
  else
    echo "FAILED $cfg"
  fi
done
