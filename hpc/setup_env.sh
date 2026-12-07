#!/usr/bin/env bash
# One-time setup. Run on a LOGIN node: bash hpc/setup_env.sh
# Creates a venv on scratch, installs deps, and pre-downloads model weights.
source "$(dirname "$0")/common.sh"

if [[ ! -d "$MG_VENV" ]]; then
  python3 -m venv "$MG_VENV"
  source "$MG_VENV/bin/activate"
fi
python -m pip install --upgrade pip
# Default PyTorch wheels bundle their own CUDA runtime; they only need a recent NVIDIA driver.
pip install -e ".[gpu,dev]"

python - <<'PY'
from huggingface_hub import snapshot_download
for repo in ["Qwen/Qwen2.5-3B-Instruct", "BAAI/bge-small-en-v1.5"]:
    path = snapshot_download(repo)
    print(f"cached {repo} -> {path}")
PY
echo "Env ready at $MG_VENV, HF cache at $HF_HOME"
