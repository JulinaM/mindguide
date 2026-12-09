#!/usr/bin/env bash
#SBATCH --job-name=mg-bench-hf
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
# In-process HF benchmarks: bf16 vs bitsandbytes 8-bit vs 4-bit. Needs the FAISS index (make index).
# CONFIGS picks configs (make bench-hf submits one job per config); BENCH_ARGS=--quick for a dry run.
source "$SLURM_SUBMIT_DIR/hpc/common.sh"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
[[ -f data/bench/prompts.json ]] || python -m mindguide.bench.prompts
for cfg in ${CONFIGS:-hf_bf16 hf_8bit hf_4bit}; do
  python -m mindguide.bench.benchmark --config configs/inference/$cfg.yaml ${BENCH_ARGS:-} || echo "FAILED $cfg"
done
