"""Split sectioned docs into overlapping, heading-aware chunks.

Output: data/processed/chunks.jsonl with {chunk_id, doc_id, org, url, title, heading, text}.
Chunk text is prefixed with "Title > Heading" so the embedding sees the context.
"""
from __future__ import annotations

import argparse
import json

from mindguide.config import load_yaml, repo_path


def split_words(text: str, max_words: int, overlap: int) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [" ".join(words)] if words else []
    step = max(1, max_words - overlap)
    out = []
    for start in range(0, len(words), step):
        piece = words[start:start + max_words]
        out.append(" ".join(piece))
        if start + max_words >= len(words):
            break
    return out


def chunk_doc(doc: dict, max_words: int, overlap: int, min_words: int) -> list[dict]:
    chunks = []
    # Merge small consecutive sections so we don't index 20-word fragments
    merged: list[dict] = []
    for s in doc["sections"]:
        if merged and len(merged[-1]["text"].split()) < min_words:
            merged[-1] = {"heading": merged[-1]["heading"], "text": merged[-1]["text"] + "\n" + s["text"]}
        else:
            merged.append(dict(s))
    for s in merged:
        for piece in split_words(s["text"], max_words, overlap):
            if len(piece.split()) < min_words and chunks:
                continue
            chunks.append({
                "chunk_id": f"{doc['id']}#{len(chunks)}",
                "doc_id": doc["id"],
                "org": doc["org"],
                "url": doc["url"],
                "title": doc["title"],
                "heading": s["heading"],
                "text": piece,
            })
    return chunks


def embed_text(chunk: dict) -> str:
    return f"{chunk['title']} > {chunk['heading']}\n{chunk['text']}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/rag.yaml")
    args = ap.parse_args(argv)
    cfg = load_yaml(args.config)
    c = cfg["chunking"]
    pdir = repo_path(cfg["processed_dir"])
    n = 0
    with open(pdir / "docs.jsonl") as fin, open(pdir / "chunks.jsonl", "w") as fout:
        for line in fin:
            for ch in chunk_doc(json.loads(line), c["max_words"], c["overlap_words"], c["min_words"]):
                fout.write(json.dumps(ch) + "\n")
                n += 1
    print(f"wrote {n} chunks to {pdir / 'chunks.jsonl'}")


if __name__ == "__main__":
    main()
