from fastapi.testclient import TestClient

from mindguide.api import main
from mindguide.pipeline import MindGuidePipeline
from tests.conftest import FakeBackend, FakeRetriever


def client():
    main.STATE["pipeline"] = MindGuidePipeline(FakeBackend(), FakeRetriever())
    return TestClient(main.app)


def test_ask_returns_citations():
    with client() as c:
        r = c.post("/ask", json={"question": "What is anxiety?"})
        assert r.status_code == 200
        body = r.json()
        assert body["route"] == "answer" and len(body["citations"]) == 2 and "disclaimer" in body


def test_ask_validates_input():
    with client() as c:
        assert c.post("/ask", json={"question": ""}).status_code == 422


def test_crisis_route():
    with client() as c:
        assert c.post("/ask", json={"question": "I want to end my life"}).json()["route"] == "crisis"
