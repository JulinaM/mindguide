#!/usr/bin/env bash
#SBATCH --job-name=mg-smoke
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
source "$SLURM_SUBMIT_DIR/hpc/common.sh"
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv
python scripts/smoke_test.py --out reports/phase0/smoke_test.json
