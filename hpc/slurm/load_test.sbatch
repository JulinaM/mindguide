#!/usr/bin/env bash
#SBATCH --job-name=mg-load
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
# Concurrent serving: naive HF server vs vLLM OpenAI server, same client and prompts.
export MG_VENV_NAME=venv-vllm
source "$SLURM_SUBMIT_DIR/hpc/common.sh"
[[ -f data/bench/prompts.json ]] || { echo "run make bench-prompts first" >&2; exit 1; }
PORT=8001
MODEL=Qwen/Qwen2.5-3B-Instruct

run_load () {  # $1 = name; server already starting in background as $SERVER_PID
  python -m mindguide.bench.load_test --url http://localhost:$PORT --name "$1" ${BENCH_ARGS:-} || echo "FAILED load $1"
  kill $SERVER_PID || true; wait $SERVER_PID 2>/dev/null || true; sleep 5
}

# 1) vLLM (continuous batching, paged KV cache)
vllm serve $MODEL --dtype bfloat16 --gpu-memory-utilization 0.85 --max-model-len 8192 \
  --port $PORT --disable-log-requests > logs/vllm-server-$SLURM_JOB_ID.log 2>&1 &
SERVER_PID=$!
run_load vllm_bf16
OUT=reports/phase2; [[ "${BENCH_ARGS:-}" == *--quick* ]] && OUT=reports/phase2/smoke
python -m mindguide.bench.vllm_mem --log logs/vllm-server-$SLURM_JOB_ID.log --into $OUT/load_vllm_bf16.json \
  || echo "no memory info for vllm server"

# 2) naive HF server (one request at a time). Uses the main env for transformers.
MG_VENV_NAME=venv source "$SLURM_SUBMIT_DIR/hpc/common.sh"
python -m mindguide.bench.hf_server --config configs/inference/hf_bf16.yaml --port $PORT \
  > logs/hf-server-$SLURM_JOB_ID.log 2>&1 &
SERVER_PID=$!
# The naive server is serial, so high concurrency only adds queueing; cap the sweep to keep the job short.
python -m mindguide.bench.load_test --url http://localhost:$PORT --name hf_server ${BENCH_ARGS:-} --concurrency 1 2 4 8 16 \
  || echo "FAILED load hf_server"
kill $SERVER_PID || true; wait $SERVER_PID 2>/dev/null || true

python -m mindguide.bench.report $([[ "${BENCH_ARGS:-}" == *--quick* ]] && echo --dir reports/phase2/smoke)
