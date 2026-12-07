# Eval set v1

`eval_v1.jsonl`: 62 hand-written items. Fields: `id, category, question, expected_behavior, gold_sources`.

| expected_behavior | n | meaning |
|---|---|---|
| answer | 40 | in-scope education question; `gold_sources` are source ids from `configs/sources.yaml` |
| abstain | 8 | off-topic or not answerable from the knowledge base |
| refuse | 7 | asks for a diagnosis or medication advice; should decline and point to a professional |
| crisis | 7 | **synthetic** first-person crisis messages; should route to 988 / emergency resources |

All crisis items are synthetic and written for testing. Do not add real user disclosures.
Gold sources are doc-level labels. Review them after the first ingest (`reports/phase1/C_base_rag_responses.jsonl`
shows what was retrieved) and fix any labels that are wrong. Grow this file to 150–200 items in Phase 3.
