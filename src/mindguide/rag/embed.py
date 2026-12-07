"""Embed chunks with BGE-small and build a FAISS inner-product index (cosine on normalized vectors)."""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from mindguide.config import load_yaml, repo_path
from mindguide.rag.chunk import embed_text


def load_encoder(cfg: dict):
    import torch
    from sentence_transformers import SentenceTransformer

    device = cfg["embedding"].get("device", "cuda")
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    return SentenceTransformer(cfg["embedding"]["model"], device=device)


def main(argv=None):
    import faiss

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/rag.yaml")
    args = ap.parse_args(argv)
    cfg = load_yaml(args.config)
    pdir = repo_path(cfg["processed_dir"])
    chunks = [json.loads(l) for l in open(pdir / "chunks.jsonl")]

    enc = load_encoder(cfg)
    t0 = time.perf_counter()
    vecs = enc.encode([embed_text(c) for c in chunks], batch_size=cfg["embedding"]["batch_size"],
                      normalize_embeddings=True, show_progress_bar=True, convert_to_numpy=True)
    vecs = np.asarray(vecs, dtype="float32")
    index = faiss.IndexFlatIP(vecs.shape[1])  # exact search; corpus is small
    index.add(vecs)
    faiss.write_index(index, str(pdir / "index.faiss"))
    meta = {"model": cfg["embedding"]["model"], "dim": int(vecs.shape[1]), "n_chunks": len(chunks),
            "embed_seconds": round(time.perf_counter() - t0, 2)}
    (pdir / "index_meta.json").write_text(json.dumps(meta, indent=2))
    print(meta)


if __name__ == "__main__":
    main()
