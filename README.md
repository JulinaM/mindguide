# MindGuide

A source-grounded mental health **information** assistant built on Qwen2.5-3B-Instruct with
retrieval-augmented generation (RAG), a safety screen, an evaluation harness, and (in later phases)
inference benchmarking and QLoRA fine-tuning.

> MindGuide is an educational project. It does not diagnose, prescribe, or replace a licensed
> professional, and it has not been clinically validated. In the US, call or text **988** in a crisis.

## Status

| Phase | Scope | Status |
|---|---|---|
| 0 | HPC environment, GPU smoke test | ready to run |
| 1 | RAG + crisis screen + FastAPI + eval harness (A: base, C: base+RAG) | code complete, needs first cluster run |
| 2 | Inference benchmarks: HF vs 4/8-bit vs vLLM, batching, context length, concurrent serving | code complete, needs first cluster run |
| 3 | QLoRA SFT on MentalChat16K, configs B and D | planned |
| 4 | Docker/Apptainer, MLflow, final report | planned |

## Architecture (Phase 1)

```
question ──► crisis screen ──(crisis)──► fixed 988 / emergency response (no LLM call)
                 │
                 ▼
          BGE-small query embedding ──► FAISS (cosine) top-5 chunks
                 │                         │ best score < min_score ──► abstain
                 ▼
          grounded prompt (numbered sources) ──► Qwen2.5-3B-Instruct (HF Transformers, bf16)
                 │
                 ▼
          citation parsing + validation ──► answer + [n] citations with org/title/URL
```

Knowledge base: ~30 curated pages from NIMH, MedlinePlus (health topics), SAMHSA and the 988 Lifeline
(`configs/sources.yaml`). Scraped text stays in `data/raw` and `data/processed` (gitignored).

## Repository layout

```
configs/            rag.yaml, inference.yaml, eval.yaml, sources.yaml
data/eval/          eval_v1.jsonl (62 hand-written items, committed)
hpc/                env setup + SLURM job scripts
scripts/            smoke_test.py
src/mindguide/
  rag/              ingest, chunk, embed (FAISS), retrieve, prompt + citation parsing
  inference/        backend interface + Hugging Face backend (TTFT / tokens/s timing)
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

## Phase 2: inference benchmarks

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
- **Memory**: torch peak allocation for HF; whole-GPU `nvidia-smi` usage for vLLM, which pre-allocates
  `gpu_memory_utilization` of the GPU for weights plus KV cache.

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
