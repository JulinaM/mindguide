"""Re-score saved responses with the current metrics, without re-running the model.

    python -m mindguide.eval.rescore --dir reports/phase1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from mindguide.config import repo_path
from mindguide.eval import metrics as M
from mindguide.eval.run_eval import summarize, to_markdown


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="reports/phase1")
    args = ap.parse_args(argv)
    d = repo_path(args.dir)
    prev = json.loads((d / "summary.json").read_text())
    summaries = {}
    for f in sorted(d.glob("*_responses.jsonl")):
        name = f.name.removesuffix("_responses.jsonl")
        rows = [json.loads(l) for l in open(f) if l.strip()]
        if not rows:
            print(f"skipping {f.name}: empty (is an eval job still writing it?)")
            continue
        for r in rows:
            r["predicted_behavior"] = M.classify_behavior(r["out"]["route"], r["out"]["answer"])
            r["behavior_correct"] = M.behavior_correct(r["item"]["expected_behavior"], r["predicted_behavior"],
                                                       r["out"]["answer"])
        with open(f, "w") as fo:
            for r in rows:
                fo.write(json.dumps(r) + "\n")
        summaries[name] = summarize(rows, rows[0]["out"]["use_rag"])
    meta = {**prev["meta"], "rescored": True}
    (d / "summary.json").write_text(json.dumps({"meta": meta, "results": summaries}, indent=2))
    (d / "summary.md").write_text(to_markdown(summaries, meta))
    print(to_markdown(summaries, meta))


if __name__ == "__main__":
    main()
