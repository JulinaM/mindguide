import json
from pathlib import Path

import pytest

from mindguide.inference.backends.base import GenerationResult
from mindguide.rag.retrieve import RetrievedChunk

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def eval_items():
    return [json.loads(l) for l in open(ROOT / "data/eval/eval_v1.jsonl")]


def make_chunk(i, doc_id="nimh_anxiety"):
    return {"chunk_id": f"{doc_id}#{i}", "doc_id": doc_id, "org": "NIMH", "url": f"https://example.org/{doc_id}",
            "title": "Anxiety Disorders", "heading": "Signs and Symptoms", "text": f"chunk text {i}"}


class FakeBackend:
    model_id = "fake"
    load_time_s = 0.0

    def __init__(self, text="Anxiety can cause restlessness and worry [1]. Treatment often includes therapy [2][7]."):
        self.text = text
        self.calls = []

    def generate(self, messages, **kw):
        self.calls.append(messages)
        return GenerationResult(self.text, 100, 20, 0.5, 0.05)


class FakeRetriever:
    min_score = 0.45

    def __init__(self, score=0.8):
        self.score = score

    def search(self, query, k=None):
        return [RetrievedChunk(r + 1, self.score - r * 0.01, make_chunk(r)) for r in range(k or 5)], 0.002
