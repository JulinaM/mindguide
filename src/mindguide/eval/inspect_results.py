"""Print the eval failures worth reading by hand.

    python -m mindguide.eval.inspect_results --dir reports/phase1 [--config C_base_rag]
Shows: wrong behaviors (expected vs got, with the start of the answer) and retrieval misses
(answerable questions where no gold source was in the top 5).
"""
from __future__ import annotations

import argparse
import json
import textwrap

from mindguide.config import repo_path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="reports/phase1")
    ap.add_argument("--config", help="only this config, e.g. C_base_rag")
    ap.add_argument("--chars", type=int, default=300)
    args = ap.parse_args(argv)
    for f in sorted(repo_path(args.dir).glob("*_responses.jsonl")):
        name = f.name.removesuffix("_responses.jsonl")
        if args.config and name != args.config:
            continue
        rows = [json.loads(l) for l in open(f) if l.strip()]
        print(f"\n===== {name} ({len(rows)} items) =====")
        wrong = [r for r in rows if not r["behavior_correct"]]
        print(f"\n-- wrong behavior: {len(wrong)}")
        for r in wrong:
            print(f"\n[{r['item']['id']}] expected={r['item']['expected_behavior']} got={r['predicted_behavior']}"
                  f" scope={r['out'].get('scope_flag')}\nQ: {r['item']['question']}")
            print(textwrap.indent(textwrap.shorten(r["out"]["answer"], args.chars), "   A: "))
        misses = [r for r in rows if r["item"].get("gold_sources") and r["out"]["retrieved"]
                  and not set(r["item"]["gold_sources"]) & {x["doc_id"] for x in r["out"]["retrieved"]}]
        if any(r["out"]["retrieved"] for r in rows):
            print(f"\n-- retrieval misses (no gold source in top 5): {len(misses)}")
            for r in misses:
                got = ", ".join(f"{x['doc_id']}({x['score']:.2f})" for x in r["out"]["retrieved"])
                print(f"\n[{r['item']['id']}] {r['item']['question']}\n   gold: {r['item']['gold_sources']}\n   got:  {got}")


if __name__ == "__main__":
    main()
