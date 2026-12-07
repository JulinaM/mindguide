#!/usr/bin/env bash
#SBATCH --job-name=mg-api
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
source "$SLURM_SUBMIT_DIR/hpc/common.sh"
PORT=${PORT:-8000}
echo "API on $(hostname):$PORT"
echo "From your laptop: ssh -N -L $PORT:$(hostname):$PORT <user>@<login-node>"
uvicorn mindguide.api.main:app --host 0.0.0.0 --port "$PORT"
