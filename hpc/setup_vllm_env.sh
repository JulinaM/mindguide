#!/usr/bin/env bash
# Separate env for vLLM (it pins its own torch/CUDA build). Run on a LOGIN node: bash hpc/setup_vllm_env.sh
# Recent vLLM needs Python >= 3.11. Pick the interpreter with MG_PYTHON, e.g.
#   module load python/3.12 && MG_PYTHON=python3.12 bash hpc/setup_vllm_env.sh
export MG_VENV_NAME=venv-vllm
source "$(dirname "$0")/common.sh"
PY="${MG_PYTHON:-python3}"
if [[ ! -d "$MG_VENV" ]]; then
  "$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' || {
    echo "vLLM needs Python >= 3.11, but $PY is $("$PY" --version 2>&1). Set MG_PYTHON (see top of this file)." >&2
    exit 1; }
  "$PY" -m venv "$MG_VENV"
  source "$MG_VENV/bin/activate"
fi
python -m pip install --upgrade pip
pip install vllm
pip install pyyaml httpx numpy "fastapi>=0.110" uvicorn sentence-transformers faiss-cpu requests beautifulsoup4 matplotlib
pip install -e . --no-deps
python - <<'PY'
from huggingface_hub import snapshot_download
for repo in ["Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-3B-Instruct-AWQ", "Qwen/Qwen2.5-3B-Instruct-GPTQ-Int8",
             "BAAI/bge-small-en-v1.5"]:
    try:
        print("cached", repo, "->", snapshot_download(repo))
    except Exception as e:  # keep going; the matching benchmark config will fail loudly later
        print("FAILED to download", repo, e)
import vllm, torch
print("vllm", vllm.__version__, "torch", torch.__version__, "cuda", torch.version.cuda)
PY
