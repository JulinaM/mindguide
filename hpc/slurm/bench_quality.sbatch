#!/usr/bin/env bash
#SBATCH --job-name=mg-bench-quality
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
# Does quantization hurt answer quality? Re-run the Phase 1 RAG eval (config C) on each quantized backend.
source "$SLURM_SUBMIT_DIR/hpc/common.sh"
for cfg in hf_8bit hf_4bit; do
  python -m mindguide.eval.run_eval --inference-config configs/inference/$cfg.yaml --only C_base_rag \
    --out-dir reports/phase2/quality_$cfg || echo "FAILED $cfg"
done
MG_VENV_NAME=venv-vllm source "$SLURM_SUBMIT_DIR/hpc/common.sh"
for cfg in vllm_bf16 vllm_gptq_int8 vllm_awq; do
  python -m mindguide.eval.run_eval --inference-config configs/inference/$cfg.yaml --only C_base_rag \
    --out-dir reports/phase2/quality_$cfg || echo "FAILED $cfg"
done
