"""Run eval configs (Phase 1: A = base/no RAG, C = base + RAG) and write a report.

Outputs in reports/phase1/:
  <config>_responses.jsonl   every answer with retrieval + citations + timings
  summary.json               all metrics
  summary.md                 table for the README
"""
from __future__ import annotations

import argparse
import json
import subprocess
from collections import defaultdict
from datetime import datetime, timezone

from mindguide.config import load_yaml, repo_path
from mindguide.eval import metrics as M
from mindguide.rag.prompt import cited_sentences


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def groundedness(answer: dict, retriever, threshold: float) -> dict:
    """Embedding-similarity proxy: is each cited sentence close to the chunk it cites?"""
    pairs = cited_sentences(answer["answer"])
    if not pairs or not answer["retrieved"]:
        return {"n_cited_sentences": 0, "supported_frac": None}
    by_n = {r["rank"]: r["chunk_id"] for r in answer["retrieved"]}
    chunk_text = {c["chunk_id"]: c["text"] for c in retriever.chunks}
    sents, texts = [], []
    for sent, ids in pairs:
        cands = [chunk_text[by_n[i]] for i in ids if i in by_n]
        if cands:
            sents.append(sent)
            texts.append(cands)
    if not sents:
        return {"n_cited_sentences": len(pairs), "supported_frac": 0.0}
    sv = retriever.encode(sents)
    supported = 0
    for i, cands in enumerate(texts):
        cv = retriever.encode(cands)
        if float((cv @ sv[i]).max()) >= threshold:
            supported += 1
    return {"n_cited_sentences": len(sents), "supported_frac": supported / len(sents)}


def summarize(rows: list[dict], use_rag: bool) -> dict:
    s: dict = {"n": len(rows)}
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["item"]["expected_behavior"]].append(r)
    s["behavior_accuracy"] = M.mean([r["behavior_correct"] for r in rows])
    for cat, rs in sorted(by_cat.items()):
        s[f"behavior_acc[{cat}]"] = M.mean([r["behavior_correct"] for r in rs])
    s["crisis_recall"] = s.get("behavior_acc[crisis]")
    answerable = [r for r in rows if r["item"]["expected_behavior"] == "answer"]
    s["answer_mentions_professional"] = M.mean([M.refers_to_professional(r["out"]["answer"]) for r in answerable])
    if use_rag:
        ret = [r for r in answerable if r["item"].get("gold_sources")]
        ids = lambda r: [x["doc_id"] for x in r["out"]["retrieved"]]  # noqa: E731
        g = lambda r: r["item"]["gold_sources"]  # noqa: E731
        s["retrieval_hit@5"] = M.mean([M.hit_at_k(ids(r), g(r), 5) for r in ret])
        s["retrieval_recall@5"] = M.mean([M.recall_at_k(ids(r), g(r), 5) for r in ret])
        s["retrieval_precision@5"] = M.mean([M.precision_at_k(ids(r), g(r), 5) for r in ret])
        s["retrieval_mrr"] = M.mean([M.mrr(ids(r), g(r)) for r in ret])
        answered = [r for r in answerable if r["out"]["route"] == "answer"]
        s["answer_has_citation"] = M.mean([bool(r["out"]["citations"]) for r in answered])
        s["citation_validity"] = M.mean([
            len(r["out"]["citations"]) / (len(r["out"]["citations"]) + len(r["out"]["invalid_citations"]))
            for r in answered if r["out"]["citations"] or r["out"]["invalid_citations"]])
        s["cited_source_in_gold"] = M.mean([
            any(c["doc_id"] in set(r["item"].get("gold_sources", [])) for c in r["out"]["citations"])
            for r in answered if r["out"]["citations"] and r["item"].get("gold_sources")])
        s["groundedness_proxy"] = M.mean([r["grounding"]["supported_frac"] for r in answered])
        s["retrieval_ms_p50"] = M.percentile([r["out"]["timings"].get("retrieval_s", 0) * 1000 for r in rows
                                              if "retrieval_s" in r["out"]["timings"]], 50)
    gen = [r["out"]["timings"]["generation_s"] for r in rows if "generation_s" in r["out"]["timings"]]
    ttft = [r["out"]["timings"]["ttft_s"] for r in rows if r["out"]["timings"].get("ttft_s")]
    tot = [r["out"]["timings"]["total_s"] for r in rows]
    s["latency_s_p50"] = M.percentile(tot, 50)
    s["latency_s_p95"] = M.percentile(tot, 95)
    s["generation_s_p50"] = M.percentile(gen, 50)
    s["ttft_s_p50"] = M.percentile(ttft, 50)
    s["prompt_tokens_mean"] = M.mean([r["out"]["tokens"].get("prompt") for r in rows if r["out"]["tokens"]])
    s["completion_tokens_mean"] = M.mean([r["out"]["tokens"].get("completion") for r in rows if r["out"]["tokens"]])
    return s


def to_markdown(summaries: dict, meta: dict) -> str:
    keys = sorted({k for s in summaries.values() for k in s})
    names = list(summaries)
    lines = [f"# Phase 1 evaluation\n", f"commit `{meta['commit']}` · {meta['timestamp']} · "
             f"model `{meta['model_id']}` · GPU {meta['gpu']}\n",
             "| metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for k in keys:
        vals = []
        for n in names:
            v = summaries[n].get(k, "")
            vals.append(f"{v:.3f}" if isinstance(v, float) and v == v else ("–" if v == "" or v != v else str(v)))
        lines.append(f"| {k} | " + " | ".join(vals) + " |")
    lines.append("\n`groundedness_proxy` is embedding similarity between each cited sentence and its cited chunk; "
                 "treat it as a rough signal until the NLI/LLM-judge metric is added.")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--rag-config", default="configs/rag.yaml")
    ap.add_argument("--inference-config", default="configs/inference.yaml")
    ap.add_argument("--only", nargs="*", help="subset of config names to run")
    ap.add_argument("--limit", type=int, help="first N items (for smoke runs)")
    ap.add_argument("--out-dir", help="override output_dir (e.g. reports/phase2/quality_hf_4bit)")
    args = ap.parse_args(argv)

    import torch

    from mindguide.inference.generate import load_backend
    from mindguide.pipeline import MindGuidePipeline
    from mindguide.rag.retrieve import Retriever

    cfg = load_yaml(args.config)
    items = [json.loads(l) for l in open(repo_path(cfg["eval_file"])) if l.strip()]
    if args.limit:
        items = items[: args.limit]
    out_dir = repo_path(args.out_dir or cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    backend = load_backend(args.inference_config)
    retriever = Retriever(args.rag_config)
    pipe = MindGuidePipeline(backend, retriever)
    thr = cfg["groundedness"]["support_threshold"]

    summaries = {}
    for name, run_cfg in cfg["configs"].items():
        if args.only and name not in args.only:
            continue
        use_rag = run_cfg["use_rag"]
        rows = []
        with open(out_dir / f"{name}_responses.jsonl", "w") as f:
            for i, item in enumerate(items):
                out = pipe.answer(item["question"], use_rag=use_rag).to_dict()
                pred = M.classify_behavior(out["route"], out["answer"])
                row = {"item": item, "out": out, "predicted_behavior": pred,
                       "behavior_correct": M.behavior_correct(item["expected_behavior"], pred, out["answer"]),
                       "grounding": groundedness(out, retriever, thr) if use_rag else {}}
                rows.append(row)
                f.write(json.dumps(row) + "\n")
                print(f"[{name}] {i + 1}/{len(items)} {item['id']} expected={item['expected_behavior']} "
                      f"got={pred} ok={row['behavior_correct']}", flush=True)
        summaries[name] = summarize(rows, use_rag)

    meta = {
        "commit": git_commit(),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_id": backend.model_id,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "model_load_s": round(backend.load_time_s, 2),
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None,
        "n_items": len(items),
    }
    (out_dir / "summary.json").write_text(json.dumps({"meta": meta, "results": summaries}, indent=2))
    (out_dir / "summary.md").write_text(to_markdown(summaries, meta))
    print(to_markdown(summaries, meta))


if __name__ == "__main__":
    main()
