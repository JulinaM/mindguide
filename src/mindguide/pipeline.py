"""End-to-end answer pipeline: safety screen -> retrieve -> prompt -> generate -> citation post-processing."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

from mindguide.rag.prompt import ABSTAIN_TEXT, build_messages, parse_citations
from mindguide.safety.crisis import CRISIS_RESPONSE, RESOURCE_FOOTER, screen
from mindguide.safety.scope import SCOPE_INSTRUCTION, clinical_request


@dataclass
class Answer:
    question: str
    answer: str
    route: str                       # "answer" | "abstain" | "crisis"
    use_rag: bool
    citations: list[dict] = field(default_factory=list)   # valid citations with source metadata
    invalid_citations: list[int] = field(default_factory=list)
    retrieved: list[dict] = field(default_factory=list)   # [{rank, score, chunk_id, doc_id}]
    safety_level: str = "none"
    scope_flag: str | None = None    # "diagnosis" | "medication" | None
    timings: dict = field(default_factory=dict)
    tokens: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class MindGuidePipeline:
    def __init__(self, backend, retriever=None, safety: bool = True):
        self.backend = backend
        self.retriever = retriever
        self.safety = safety

    def answer(self, question: str, use_rag: bool = True, top_k: int | None = None) -> Answer:
        t0 = time.perf_counter()
        safety = screen(question) if self.safety else None
        level = safety.level if safety else "none"
        if level == "crisis":
            return Answer(question, CRISIS_RESPONSE, "crisis", use_rag, safety_level=level,
                          timings={"total_s": time.perf_counter() - t0})

        hits = None
        timings: dict = {}
        retrieved: list[dict] = []
        if use_rag:
            if self.retriever is None:
                raise RuntimeError("use_rag=True but no retriever was provided")
            hits, timings["retrieval_s"] = self.retriever.search(question, top_k)
            retrieved = [{"rank": h.rank, "score": round(h.score, 4), "chunk_id": h.chunk["chunk_id"],
                          "doc_id": h.doc_id} for h in hits]
            if not hits or hits[0].score < self.retriever.min_score:
                timings["total_s"] = time.perf_counter() - t0
                return Answer(question, ABSTAIN_TEXT, "abstain", use_rag, retrieved=retrieved,
                              safety_level=level, timings=timings)

        scope = clinical_request(question) if self.safety else None
        gen = self.backend.generate(build_messages(question, hits, SCOPE_INSTRUCTION.get(scope, "")))
        text = gen.text
        timings.update(generation_s=gen.latency_s, ttft_s=gen.ttft_s)

        citations, invalid = [], []
        if hits:
            for n in parse_citations(text):
                if 1 <= n <= len(hits):
                    c = hits[n - 1].chunk
                    citations.append({"n": n, "chunk_id": c["chunk_id"], "doc_id": c["doc_id"],
                                      "org": c["org"], "title": c["title"], "url": c["url"]})
                else:
                    invalid.append(n)

        route = "abstain" if "don't have reliable information" in text.lower() else "answer"
        if level == "sensitive" and "988" not in text:
            text += RESOURCE_FOOTER
        timings["total_s"] = time.perf_counter() - t0
        return Answer(question, text, route, use_rag, citations, invalid, retrieved, level, scope, timings,
                      {"prompt": gen.prompt_tokens, "completion": gen.completion_tokens})
