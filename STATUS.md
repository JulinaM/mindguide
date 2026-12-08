# Project status

_Last updated: 2026-12-08_

| Phase | Scope | Status |
|---|---|---|
| 0 | HPC env, GPU smoke test | ✅ done |
| 1 | RAG + safety guards + FastAPI + eval harness (A: base, C: base+RAG) | ✅ done (`83fc1d5`, reports in `reports/phase1/`) |
| 2 | Inference benchmarks: HF bf16 / 8-bit / 4-bit vs vLLM bf16 / GPTQ-int8 / AWQ; batching, context, concurrency; quality under quantization | 🔧 PR #1; smoke run passed for HF and vLLM (2026-12-08); full runs in progress |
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

## Decisions
- Build order: RAG + eval first, then serving benchmarks, then fine-tuning (highest MLE-interview value first).
- Crisis messages bypass the LLM with a fixed 988/911 response.
- Diagnosis/medication questions get an explicit "decline the personal call, refer to a clinician" instruction
  (with RAG the model otherwise answered them from the sources).

## Open items
- Phase 2: PR #1 (`claude/project-thread-t76foe`) holds the benchmark harness; smoke run passed on HF and vLLM. Run order:
  `pip install -e ".[gpu,dev]"`, `bash hpc/setup_vllm_env.sh`, `make bench-prompts`, `make bench-smoke`, then
  `make bench-hf bench-vllm load-test bench-quality` and `make bench-report`.
- **TODO (evaluation review): make behavior metrics consistent.** `behavior_acc[cat]` is already a per-class
  (lenient) recall and `crisis_recall` is a redundant alias. Planned: 4x4 confusion matrix (expected x predicted);
  strict per-class precision / recall / F1; keep lenient rates as `acceptable_rate[cat]`; drop the alias and
  compare `recall[crisis]` to the 95% target; add false-refusal and false-crisis rates. Rescore only, no GPU.
- 2 answerable questions miss retrieval (hit@5 0.95); inspect `reports/phase1/C_base_rag_responses.jsonl`.
- Replace or complement regex behavior scoring with an LLM judge; add held-out eval items.
- `groundedness_proxy` is embedding similarity only; add an NLI or LLM-judge groundedness metric.
