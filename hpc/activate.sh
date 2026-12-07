#!/usr/bin/env bash
# For interactive use on the login node:  source hpc/activate.sh
# Activates the venv and sets HF_HOME (safe to source; does not set -e in your shell).
_MG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[[ -f "$_MG_ROOT/hpc/cluster.env" ]] && source "$_MG_ROOT/hpc/cluster.env"
MG_WORKDIR="${MG_WORKDIR:-${SCRATCH:-$HOME}/mindguide_work}"
export HF_HOME="$MG_WORKDIR/hf_cache" TOKENIZERS_PARALLELISM=false
if [[ -f "$MG_WORKDIR/venv/bin/activate" ]]; then
  source "$MG_WORKDIR/venv/bin/activate" && echo "mindguide env active: $(which python)"
else
  echo "No venv at $MG_WORKDIR/venv. Run: bash hpc/setup_env.sh" >&2
fi
