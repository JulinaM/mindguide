#!/usr/bin/env bash
# Wrapper that fills partition/account/gres from hpc/cluster.env.
# Usage: bash hpc/submit.sh [sbatch options] hpc/slurm/smoke_test.sbatch [script args]
# Override the partition for one job with PARTITION=..., e.g. PARTITION=nextgen for jobs over 1 hour.
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[[ -f "$REPO_ROOT/hpc/cluster.env" ]] && source "$REPO_ROOT/hpc/cluster.env"
args=(--partition="${PARTITION:-${SLURM_PARTITION:-gpu}}" --gres="${SLURM_GRES:-gpu:1}")
[[ -n "${SLURM_ACCOUNT:-}" ]] && args+=(--account="$SLURM_ACCOUNT")
cd "$REPO_ROOT" && sbatch "${args[@]}" "$@"
