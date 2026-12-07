#!/usr/bin/env bash
#SBATCH --job-name=mg-index
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
source "$SLURM_SUBMIT_DIR/hpc/common.sh"
# Ingest needs internet; if compute nodes ever lose it, run step 1 on the login node instead.
python -m mindguide.rag.ingest --config configs/rag.yaml
python -m mindguide.rag.chunk --config configs/rag.yaml
python -m mindguide.rag.embed --config configs/rag.yaml
python -m mindguide.rag.retrieve --config configs/rag.yaml --query "What are common symptoms of anxiety?"
