#!/usr/bin/env bash
#SBATCH --job-name=mg-eval
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
source "$SLURM_SUBMIT_DIR/hpc/common.sh"
python -m mindguide.eval.run_eval --config configs/eval.yaml "$@"
