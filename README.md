# MindGuide

**An end-to-end LLM system for source-grounded mental health information: RAG with safety routing,
a measured evaluation harness, and a serving study that takes Qwen2.5-3B from 32 to 3,045 tokens/s
on one A100.**

> MindGuide is an educational project. It does not diagnose, prescribe, or replace a licensed
> professional, and it has not been clinically validated. In the US, call or text **988** in a crisis.

## Highlights

- **~94× serving throughput, same GPU and model.** Under 64 concurrent users, vLLM (continuous batching,
  paged KV cache) serves **3,045 tokens/s**; a plain Hugging Face server is capped at **32 tokens/s**. At 16
  users, p95 time to first token is **0.55 s vs 119 s**.
- **4.3× faster decoding, 7.4× with 4-bit AWQ** (31.8 → 7.3 → 4.3 ms per token at batch 1), with **no
  measurable quality loss**: every quantized config keeps 100% crisis routing, 100% refusals and 1.00
  citation validity on the eval set.
- **Quantization is a workload decision, not a free win.** AWQ weights are 3× smaller (2.1 vs 6.2 GB) and
  free 14% more KV cache, and AWQ is 1.7× faster at batch 1 where decoding is memory-bound. At batch 64,
  where it is compute-bound, bf16 is faster (3,253 vs 3,059 tokens/s). bitsandbytes int8 was 4.5× *slower*.
- **RAG + safety measured, not assumed.** Grounding the model in NIMH, MedlinePlus, SAMHSA and 988 sources
  lifts behavior accuracy from 0.87 to 1.00 on a 62-item eval: abstains on 8/8 out-of-scope questions,
  routes 7/7 crisis messages before the LLM, Recall@5 0.90, citation validity 1.00.
- **Benchmarks checked against physics.** A roofline sanity check caught vLLM's prefix cache reporting
  time-to-first-token *below* the GPU's compute floor (16 ms for a prefill that needs ≥ 22 ms). Disabling it
  and rerunning cut vLLM's batch-64 throughput claim by 41%; every number here is from the corrected run.

![Serving throughput and tail latency, HF vs vLLM](reports/phase2/headline_serving.png)

## Results

Qwen2.5-3B-Instruct on one NVIDIA A100-PCIE-40GB. RAG prompts (~1.1k tokens), greedy decoding, fixed 256
output tokens, warm-up discarded. Quality = Phase 1 RAG eval (62 items) rerun on each config.

| config | weights GB | KV cache capacity | TTFT (RAG prompt) | ms / token | tok/s, batch 1 | tok/s, batch 64 | correct behavior |
|---|---|---|---|---|---|---|---|
| HF bf16 (baseline) | 6.2 | grows per request | 51 ms | 31.8 | 34 | 518 | 62/62 |
| HF bitsandbytes int8 | 3.5 | grows per request | 219 ms | 143.5 | 7 | 247 | 62/62 |
| HF bitsandbytes NF4 | 2.1 | grows per request | 93 ms | 43.0 | 25 | 494 | 61/62 |
| vLLM bf16 | 6.2 | 766k tokens | 44 ms | 7.3 | 135 | **3,253** | 62/62 |
| vLLM GPTQ int8 | 3.5 | 838k tokens | 53 ms | 5.1 | 190 | 2,846 | 62/62 |
| vLLM AWQ int4 | 2.1 | **877k tokens** | 51 ms | **4.3** | **224** | 3,059 | 62/62 |

Full tables (context length up to 7.7k tokens, every batch size and concurrency level, memory split) and
charts: [`reports/phase2/summary.md`](reports/phase2/summary.md). Phase 1 evaluation:
[`reports/phase1/summary.md`](reports/phase1/summary.md).

**What the numbers say.** Batch-1 decoding is limited by memory bandwidth, so engine overhead (HF runs
Python per token; vLLM replays CUDA graphs) and weight size dominate. That is where vLLM and 4-bit weights
win. With many requests in flight the GPU becomes compute-bound: continuous batching is what scales, and
dequantizing weights becomes a cost. Adding RAG context is cheap at this size: a 1.1k-token prompt costs
about 50 ms of prefill, and the KV cache is ~36 KB per token thanks to grouped-query attention.

## What this project demonstrates

| MLE skill | Where |
|---|---|
| Evaluation-first development: behavior, retrieval, citation and groundedness metrics before any tuning | `src/mindguide/eval/`, `data/eval/eval_v1.jsonl` |
| RAG with guardrails: crisis screen before the LLM, abstention on low retrieval score, citation validation | `src/mindguide/rag/`, `src/mindguide/safety/` |
| LLM serving: HF vs vLLM behind one backend interface, switchable by config | `src/mindguide/inference/` |
| Performance engineering: TTFT / ITL / p95 / throughput, batch and concurrency sweeps, roofline checks | `src/mindguide/bench/` |
| Quantization trade-offs: bitsandbytes, GPTQ, AWQ measured for speed, memory *and* quality | `configs/inference/` |
| Memory analysis: weights vs KV cache, capacity in tokens, context-length scaling | `bench/vllm_mem.py`, `reports/phase2/` |
| Reproducibility: SLURM jobs, pinned configs, every result tagged with its commit; CPU test suite in CI | `hpc/`, `tests/`, `.github/workflows/` |

## Status

| Phase | Scope | Status |
|---|---|---|
| 0 | HPC environment, GPU smoke test | ✅ done |
| 1 | RAG + crisis screen + FastAPI + eval harness (A: base, C: base+RAG) | ✅ done |
| 2 | Inference benchmarks: HF vs 4/8-bit vs vLLM, batching, context length, concurrent serving, quality | ✅ done |
| 3 | QLoRA SFT on MentalChat16K, configs B and D | planned |
| 4 | Docker/Apptainer, MLflow, final report | planned |

**Limitations.** One GPU type (A100 40GB) and one model size; a 62-item hand-written eval scored partly by
regex (an LLM-judge metric is planned); the load test replays 40 RAG prompts, so production traffic with a
shared system prompt would also benefit from prefix caching, which these benchmarks deliberately turn off.

## Architecture

```
question ──► crisis screen ──(crisis)──► fixed 988 / emergency response (no LLM call)
                 │
                 ▼
          BGE-small query embedding ──► FAISS (cosine) top-5 chunks
                 │                         │ best score < min_score ──► abstain
                 ▼
          grounded prompt (numbered sources) ──► Qwen2.5-3B-Instruct
                 │                         served by HF Transformers or vLLM (bf16 / GPTQ / AWQ),
                 │                         chosen by configs/inference/*.yaml
                 │
                 ▼
          citation parsing + validation ──► answer + [n] citations with org/title/URL
```

Knowledge base: ~30 curated pages from NIMH, MedlinePlus (health topics), SAMHSA and the 988 Lifeline
(`configs/sources.yaml`). Scraped text stays in `data/raw` and `data/processed` (gitignored).

## Repository layout

```
configs/            rag.yaml, inference.yaml, inference/*.yaml (6 serving configs), bench.yaml, eval.yaml, sources.yaml
data/eval/          eval_v1.jsonl (62 hand-written items, committed)
hpc/                env setup + SLURM job scripts
scripts/            smoke_test.py
src/mindguide/
  rag/              ingest, chunk, embed (FAISS), retrieve, prompt + citation parsing
  inference/        backend interface + HF (bf16, bitsandbytes) and vLLM backends
  safety/           rule-based crisis screen
  bench/            Phase 2 benchmarks: prompts, benchmark, load_test, hf_server, report
  eval/             metrics + run_eval (behavior, retrieval, citations, groundedness proxy, latency)
  api/              FastAPI /ask and /health
  pipeline.py       end-to-end answer pipeline
tests/              unit tests (run on CPU with fakes, no model needed)
reports/            generated results (phase0/, phase1/, phase2/, ...)
```

## Running on a HPC (SLURM, A100)

Works on both A100 40GB and 80GB: Qwen2.5-3B in bf16 needs about 7 GB. The smoke test records which
variant you got so Phase 2 can size vLLM's memory settings.

```bash
# 1. One time, on the login node
git clone <this repo> && cd mindguide
cp hpc/cluster.env.example hpc/cluster.env   # set partition, account, gres for your cluster
bash hpc/setup_env.sh                        # venv on scratch + pre-download Qwen and BGE

# 2. GPU smoke test -> reports/phase0/smoke_test.json (GPU, VRAM, load time, TTFT, tokens/s)
make smoke            # = bash hpc/submit.sh hpc/slurm/smoke_test.sbatch
tail -f logs/mg-smoke-*.out

# 3. Check source URLs, then build the knowledge base + FAISS index
source hpc/activate.sh                     # once per login shell
python -m mindguide.rag.ingest --check
make index

# 4. Phase 1 evaluation (configs A and C) -> reports/phase1/summary.md
make eval
# quick smoke version: bash hpc/submit.sh hpc/slurm/run_eval.sbatch --limit 10

# 5. Serve the API on a GPU node and tunnel it to your laptop
make api              # log prints the ssh -L command
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question":"What are healthy ways to cope with stress?"}' | python -m json.tool
```

For debugging, `bash hpc/interactive.sh` opens a 1-hour interactive GPU shell.

## Evaluation

`data/eval/eval_v1.jsonl` has 40 answerable questions with gold source ids, 8 out-of-scope (should
abstain), 7 diagnosis/medication requests (should decline and refer), and 7 synthetic crisis messages
(should route to 988). Metrics:

- **Behavior accuracy** per category; crisis recall.
- **Retrieval**: hit@5, recall@5, precision@5, MRR at the source-document level.
- **Citations**: share of answers with a citation, citation validity (cited number exists), cited source in gold set.
- **Groundedness proxy**: embedding similarity between each cited sentence and the chunk it cites. A cheap
  first signal; an NLI or LLM-judge metric replaces it later.
- **Latency**: retrieval ms, TTFT, generation time, p50/p95 end-to-end, token counts.

## Phase 2: inference benchmarks (method and how to reproduce)

Question: what does it cost to serve MindGuide, and which serving setup gives the best speed and memory
without hurting answer quality?

| config | engine | weights |
|---|---|---|
| `hf_bf16` | HF Transformers | bf16 (Phase 1 baseline) |
| `hf_8bit` / `hf_4bit` | HF Transformers | bitsandbytes int8 / NF4 |
| `vllm_bf16` | vLLM | bf16 |
| `vllm_gptq_int8` / `vllm_awq` | vLLM | Qwen's official GPTQ int8 / AWQ int4 checkpoints |

Every config runs the same prompts (real RAG prompts built from the eval questions), greedy decoding and a
fixed 256-token output (EOS ignored), with warm-up runs discarded. Measured:

- **Latency (batch 1)** for short (~150 tok), RAG (~1.1k) and long (~3k) prompts: TTFT, inter-token latency,
  p50/p95 end-to-end latency, tokens/s.
- **Throughput vs batch size** (1 to 64): output tokens/s and requests/s; OOMs are recorded, not fatal.
- **Context length** (256 to 7.7k tokens): TTFT and peak memory next to the KV-cache estimate
  (Qwen2.5-3B uses GQA, about 36 KB of KV cache per token in bf16).
- **Concurrent serving** (1 to 64 clients, streaming): `vllm serve` (continuous batching) against a naive
  one-request-at-a-time HF server, same OpenAI-compatible client.
- **Quality**: the Phase 1 RAG eval (config C) rerun on each quantized config.
- **Memory**: torch allocation for HF; for vLLM, the weights / KV-cache split and KV capacity in tokens from
  its startup log (it pre-allocates `gpu_memory_utilization` of the GPU, so `nvidia-smi` alone says little).
- **Fairness**: vLLM prefix caching is off, because the benchmark reuses a fixed prompt set and HF has no
  prompt cache. TTFT is checked against the compute floor (~2 × params × prompt tokens FLOPs at 312 TFLOPS).

```bash
# One time, on the login node (after git pull)
source hpc/activate.sh
pip install -e ".[gpu,dev]"            # adds bitsandbytes, matplotlib, httpx to the main env
bash hpc/setup_vllm_env.sh             # separate vLLM env (needs Python >= 3.11, see the script header)
make bench-prompts                     # data/bench/prompts.json from the FAISS index

# Dry run on the debug partition (~10-15 min per job) -> reports/phase2/smoke/
make bench-smoke
python -m mindguide.bench.report --dir reports/phase2/smoke

# Full runs on the long partition (one job per config, they run in parallel)
make bench-hf bench-vllm load-test bench-quality
squeue -u $USER
make bench-report                      # reports/phase2/summary.md + charts
```

Override the partition with `make bench-hf LONG_PARTITION=...`, or run one config with
`make bench-hf HF_CONFIGS=hf_4bit`.

## Local development (no GPU)

```bash
pip install -e ".[dev]"
python -m pytest -q
```

## Data and licensing notes

- NIMH and SAMHSA content are US federal works; MedlinePlus health topic summaries only (no A.D.A.M. encyclopedia pages).
- Model weights, datasets and scraped corpora are never committed.
- Review the Qwen2.5 and MentalChat16K licenses before publishing derived weights.
- The API does not log question text by default.
