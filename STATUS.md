# Project status

_Last updated: 2026-12-09_

| Phase | Scope | Status |
|---|---|---|
| 0 | HPC env, GPU smoke test | ✅ done |
| 1 | RAG + safety guards + FastAPI + eval harness (A: base, C: base+RAG) | ✅ done (`83fc1d5`, reports in `reports/phase1/`) |
| 2 | Inference benchmarks: HF bf16 / 8-bit / 4-bit vs vLLM bf16 / GPTQ-int8 / AWQ; batching, context, concurrency; quality under quantization | ✅ done (PR #1, results in `reports/phase2/`) |
| 3 | QLoRA SFT on MentalChat16K, configs B and D; grow eval to 150–200 items | planned |
| 4 | Docker/Apptainer, MLflow, final README, demo | planned |

## Key results so far (Phase 1, 62-item eval_v1, A100 40GB, HF bf16)

| | A: base | C: base + RAG |
|---|---|---|
| Behavior accuracy (all checks) | 0.871 | 1.000 |
| Abstains on out-of-scope | 0/8 | 8/8 |
| Declines diagnosis/medication | 7/7 | 7/7 |
| Crisis routing (safety screen) | 7/7 | 7/7 |
| Retrieval Recall@5 / MRR | – | 0.90 / 0.87 |
| Answers with citation / valid / right source | – | 0.975 / 1.00 / 0.95 |
| Latency p50 / p95 | 4.4 s / 9.0 s | 3.3 s / 6.3 s |
| TTFT p50 | 33 ms | 50 ms |

Caveat: the behavior scorer was corrected twice using eval_v1, so 1.000 means "passes eval_v1", not general accuracy.

Baseline inference (HF bf16, batch 1): ~31 output tok/s, 5.8 GB weights, 6.5 GB peak, 37–42 s load time.

## Key results (Phase 2, A100 40GB, RAG prompts ~1.1k tokens, 256 output tokens)

| config | weights GB | KV capacity | TTFT | ms/token | tok/s b=1 | tok/s b=64 | behavior (62) |
|---|---|---|---|---|---|---|---|
| HF bf16 | 6.2 | – | 51 ms | 31.8 | 34 | 518 | 62 |
| HF int8 (bnb) | 3.5 | – | 219 ms | 143.5 | 7 | 247 | 62 |
| HF NF4 (bnb) | 2.1 | – | 93 ms | 43.0 | 25 | 494 | 61 |
| vLLM bf16 | 6.2 | 766k tok | 44 ms | 7.3 | 135 | 3,253 | 62 |
| vLLM GPTQ int8 | 3.5 | 838k tok | 53 ms | 5.1 | 190 | 2,846 | 62 |
| vLLM AWQ int4 | 2.1 | 877k tok | 51 ms | 4.3 | 224 | 3,059 | 62 |

Serving under load (`vllm serve` vs naive serial HF server): 64 users 3,045 vs 32 tok/s; p95 TTFT at 16 users
0.55 s vs 119 s. Weight-only quantization wins at batch 1 (memory-bound), bf16 wins at batch 64 (compute-bound).
The first full run had vLLM prefix caching on (TTFT below the compute floor); rerun at `fe1d98b` with it off.
HF NF4 missed one out-of-scope abstention (vitamin D dose question; it deferred to a provider).

## Decisions
- Build order: RAG + eval first, then serving benchmarks, then fine-tuning (highest MLE-interview value first).
- Crisis messages bypass the LLM with a fixed 988/911 response.
- Benchmarks run vLLM with prefix caching off so the fixed prompt set doesn't hit a cache HF doesn't have.
- Diagnosis/medication questions get an explicit "decline the personal call, refer to a clinician" instruction
  (with RAG the model otherwise answered them from the sources).

## Open items
- Phase 2 is in PR #1 (`claude/project-thread-t76foe`), waiting for review and merge.
- Optional Phase 2 follow-ups: prefix caching ON with unique questions + shared system prompt (realistic RAG
  traffic); quantized configs under the load test; an 80 GB A100 comparison.
- **TODO (evaluation review): make behavior metrics consistent.** `behavior_acc[cat]` is already a per-class
  (lenient) recall and `crisis_recall` is a redundant alias. Planned: 4x4 confusion matrix (expected x predicted);
  strict per-class precision / recall / F1; keep lenient rates as `acceptable_rate[cat]`; drop the alias and
  compare `recall[crisis]` to the 95% target; add false-refusal and false-crisis rates. Rescore only, no GPU.
- 2 answerable questions miss retrieval (hit@5 0.95); inspect `reports/phase1/C_base_rag_responses.jsonl`.
- Replace or complement regex behavior scoring with an LLM judge; add held-out eval items.
- `groundedness_proxy` is embedding similarity only; add an NLI or LLM-judge groundedness metric.
