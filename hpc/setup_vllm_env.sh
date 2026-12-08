#!/usr/bin/env bash
# Separate env for vLLM (it pins its own torch/CUDA build). Run on a LOGIN node: bash hpc/setup_vllm_env.sh
export MG_VENV_NAME=venv-vllm
source "$(dirname "$0")/common.sh"
if [[ ! -d "$MG_VENV" ]]; then
  python3 -m venv "$MG_VENV"
  source "$MG_VENV/bin/activate"
fi
python -m pip install --upgrade pip
pip install vllm
pip install pyyaml httpx numpy "fastapi>=0.110" uvicorn sentence-transformers faiss-cpu requests beautifulsoup4 matplotlib
pip install -e . --no-deps
python - <<'PY'
from huggingface_hub import snapshot_download
for repo in ["Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-3B-Instruct-AWQ"]:
    print("cached", repo, "->", snapshot_download(repo))
import vllm, torch
print("vllm", vllm.__version__, "torch", torch.__version__)
PY
