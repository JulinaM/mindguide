from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass

import numpy as np

from mindguide.config import load_yaml, repo_path


@dataclass
class RetrievedChunk:
    rank: int
    score: float
    chunk: dict

    @property
    def doc_id(self) -> str:
        return self.chunk["doc_id"]


class Retriever:
    def __init__(self, config_path: str = "configs/rag.yaml", encoder=None):
        import faiss

        from mindguide.rag.embed import load_encoder

        self.cfg = load_yaml(config_path)
        pdir = repo_path(self.cfg["processed_dir"])
        self.index = faiss.read_index(str(pdir / "index.faiss"))
        self.chunks = [json.loads(l) for l in open(pdir / "chunks.jsonl")]
        self.encoder = encoder or load_encoder(self.cfg)
        self.query_instruction = self.cfg["embedding"].get("query_instruction", "")
        self.top_k = self.cfg["retrieval"]["top_k"]
        self.min_score = self.cfg["retrieval"]["min_score"]

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        if is_query:
            texts = [self.query_instruction + t for t in texts]
        return np.asarray(self.encoder.encode(texts, normalize_embeddings=True, convert_to_numpy=True), dtype="float32")

    def search(self, query: str, k: int | None = None) -> tuple[list[RetrievedChunk], float]:
        t0 = time.perf_counter()
        q = self.encode([query], is_query=True)
        scores, ids = self.index.search(q, k or self.top_k)
        hits = [RetrievedChunk(rank=r + 1, score=float(s), chunk=self.chunks[i])
                for r, (s, i) in enumerate(zip(scores[0], ids[0])) if i >= 0]
        return hits, time.perf_counter() - t0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/rag.yaml")
    ap.add_argument("--query", required=True)
    ap.add_argument("-k", type=int, default=5)
    args = ap.parse_args(argv)
    r = Retriever(args.config)
    hits, dt = r.search(args.query, args.k)
    print(f"query: {args.query}  ({dt * 1000:.1f} ms)")
    for h in hits:
        print(f"  {h.rank}. {h.score:.3f}  {h.chunk['chunk_id']:<24} {h.chunk['heading'][:60]}")


if __name__ == "__main__":
    main()
