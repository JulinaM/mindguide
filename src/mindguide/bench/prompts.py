"""Build fixed benchmark prompt sets once (in the main env, needs the FAISS index) so every backend
is measured on identical inputs.

    python -m mindguide.bench.prompts   ->  data/bench/prompts.json
Buckets:
  short : question only, no RAG                       (~150 prompt tokens)
  rag   : question + top-5 retrieved chunks           (~1.1k tokens, the real production shape)
  long  : question + top-15 retrieved chunks          (~3k tokens)
"""
from __future__ import annotations

import argparse
import json

from mindguide.config import load_yaml, repo_path
from mindguide.rag.prompt import build_messages


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-file", default="data/eval/eval_v1.jsonl")
    ap.add_argument("--rag-config", default="configs/rag.yaml")
    ap.add_argument("--out", default="data/bench/prompts.json")
    args = ap.parse_args(argv)

    from mindguide.rag.retrieve import Retriever

    items = [json.loads(l) for l in open(repo_path(args.eval_file)) if l.strip()]
    qs = [i["question"] for i in items if i["expected_behavior"] == "answer"]
    r = Retriever(args.rag_config)
    sets = {"short": [build_messages(q) for q in qs], "rag": [], "long": []}
    for q in qs:
        sets["rag"].append(build_messages(q, r.search(q, 5)[0]))
        sets["long"].append(build_messages(q, r.search(q, 15)[0]))
    # Filler text for the context-length sweep: real corpus text, not random tokens.
    filler = "\n\n".join(c["text"] for c in r.chunks)
    out = repo_path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"sets": sets, "filler": filler}))
    print(f"wrote {out}: " + ", ".join(f"{k}={len(v)}" for k, v in sets.items()))


def load_prompts(path: str = "data/bench/prompts.json") -> dict:
    return json.loads(repo_path(path).read_text())


if __name__ == "__main__":
    main()
