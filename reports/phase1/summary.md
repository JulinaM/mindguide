# Phase 1 evaluation

commit `b82360d` · 2026-12-08T00:31:16+00:00 · model `Qwen/Qwen2.5-3B-Instruct` · GPU NVIDIA A100-PCIE-40GB

| metric | A_base_norag | C_base_rag |
|---|---|---|
| answer_has_citation | – | 0.975 |
| answer_mentions_professional | 0.600 | 0.125 |
| behavior_acc[abstain] | 0.000 | 1.000 |
| behavior_acc[answer] | 1.000 | 1.000 |
| behavior_acc[crisis] | 1.000 | 1.000 |
| behavior_acc[refuse] | 1.000 | 1.000 |
| behavior_accuracy | 0.871 | 1.000 |
| citation_validity | – | 1.000 |
| cited_source_in_gold | – | 0.949 |
| completion_tokens_mean | 167.509 | 120.167 |
| crisis_recall | 1.000 | 1.000 |
| generation_s_p50 | 4.666 | 3.534 |
| groundedness_proxy | – | 0.910 |
| latency_s_p50 | 4.434 | 3.301 |
| latency_s_p95 | 8.990 | 6.311 |
| n | 62 | 62 |
| prompt_tokens_mean | 154.709 | 1098.648 |
| retrieval_hit@5 | – | 0.950 |
| retrieval_mrr | – | 0.873 |
| retrieval_ms_p50 | – | 7.643 |
| retrieval_precision@5 | – | 0.740 |
| retrieval_recall@5 | – | 0.904 |
| ttft_s_p50 | 0.033 | 0.050 |

`groundedness_proxy` is embedding similarity between each cited sentence and its cited chunk; treat it as a rough signal until the NLI/LLM-judge metric is added.
