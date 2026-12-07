#!/usr/bin/env bash
# Grab an interactive A100 shell for debugging (1 hour).
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[[ -f "$REPO_ROOT/hpc/cluster.env" ]] && source "$REPO_ROOT/hpc/cluster.env"
args=(--partition="${SLURM_PARTITION:-gpu}" --gres="${SLURM_GRES:-gpu:1}" --cpus-per-task=8 --mem=48G --time=01:00:00)
[[ -n "${SLURM_ACCOUNT:-}" ]] && args+=(--account="$SLURM_ACCOUNT")
srun "${args[@]}" --pty bash -l
