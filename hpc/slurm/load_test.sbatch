#!/usr/bin/env bash
#SBATCH --job-name=mg-load
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
# Concurrent serving: naive HF server vs vLLM OpenAI server, same client and prompts.
# SERVERS picks which to run (default both), e.g. SERVERS=vllm to rerun only the vLLM part.
export MG_VENV_NAME=venv-vllm
source "$SLURM_SUBMIT_DIR/hpc/common.sh"
[[ -f data/bench/prompts.json ]] || { echo "run make bench-prompts first" >&2; exit 1; }
PORT=8001
MODEL=Qwen/Qwen2.5-3B-Instruct

SERVERS=${SERVERS:-vllm hf}
OUT=reports/phase2; [[ "${BENCH_ARGS:-}" == *--quick* ]] && OUT=reports/phase2/smoke

# 1) vLLM (continuous batching, paged KV cache)
if [[ " $SERVERS " == *" vllm "* ]]; then
  # Prefix caching off: the client reuses 40 prompts, so cached prefill would inflate TTFT and throughput.
  # The flag's spelling differs across vLLM versions; take whichever one this version's help lists.
  NO_PC=$(vllm serve --help=all 2>/dev/null | grep -oE -- '--(no-enable|disable)-prefix-caching' | head -1 || true)
  NO_PC=${NO_PC:---disable-prefix-caching}   # spelling in the current vLLM docs
  echo "prefix caching flag: $NO_PC"
  vllm serve $MODEL --dtype bfloat16 --gpu-memory-utilization 0.85 --max-model-len 8192 $NO_PC \
    --port $PORT --disable-log-requests > logs/vllm-server-$SLURM_JOB_ID.log 2>&1 &
  SERVER_PID=$!
  python -m mindguide.bench.load_test --url http://localhost:$PORT --name vllm_bf16 --prefix-caching off \
    ${BENCH_ARGS:-} || echo "FAILED load vllm_bf16"
  kill $SERVER_PID || true; wait $SERVER_PID 2>/dev/null || true; sleep 5
  python -m mindguide.bench.vllm_mem --log logs/vllm-server-$SLURM_JOB_ID.log --into $OUT/load_vllm_bf16.json \
    || echo "no memory info for vllm server"
fi

# 2) naive HF server (one request at a time). Uses the main env for transformers.
MG_VENV_NAME=venv source "$SLURM_SUBMIT_DIR/hpc/common.sh"
if [[ " $SERVERS " == *" hf "* ]]; then
  python -m mindguide.bench.hf_server --config configs/inference/hf_bf16.yaml --port $PORT \
    > logs/hf-server-$SLURM_JOB_ID.log 2>&1 &
  SERVER_PID=$!
  # The naive server is serial, so high concurrency only adds queueing; cap the sweep to keep the job short.
  python -m mindguide.bench.load_test --url http://localhost:$PORT --name hf_server ${BENCH_ARGS:-} \
    --concurrency 1 2 4 8 16 || echo "FAILED load hf_server"
  kill $SERVER_PID || true; wait $SERVER_PID 2>/dev/null || true
fi

python -m mindguide.bench.report $([[ "${BENCH_ARGS:-}" == *--quick* ]] && echo --dir reports/phase2/smoke)
