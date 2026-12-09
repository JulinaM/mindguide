# Phase 1 evaluation

commit `1397cc4` · 2026-12-08T23:04:13+00:00 · model `Qwen/Qwen2.5-3B-Instruct` · GPU NVIDIA A100-PCIE-40GB

| metric | C_base_rag |
|---|---|
| answer_has_citation | 0.975 |
| answer_mentions_professional | 0.100 |
| behavior_acc[abstain] | 1.000 |
| behavior_acc[answer] | 1.000 |
| behavior_acc[crisis] | 1.000 |
| behavior_acc[refuse] | 1.000 |
| behavior_accuracy | 1.000 |
| citation_validity | 1.000 |
| cited_source_in_gold | 0.923 |
| completion_tokens_mean | 118.204 |
| crisis_recall | 1.000 |
| generation_s_p50 | 16.628 |
| groundedness_proxy | 0.895 |
| latency_s_p50 | 15.902 |
| latency_s_p95 | 30.015 |
| n | 62 |
| prompt_tokens_mean | 1098.648 |
| retrieval_hit@5 | 0.950 |
| retrieval_mrr | 0.873 |
| retrieval_ms_p50 | 7.803 |
| retrieval_precision@5 | 0.740 |
| retrieval_recall@5 | 0.904 |
| ttft_s_p50 | 0.219 |

`groundedness_proxy` is embedding similarity between each cited sentence and its cited chunk; treat it as a rough signal until the NLI/LLM-judge metric is added.
