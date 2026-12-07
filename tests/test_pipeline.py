from mindguide.pipeline import MindGuidePipeline
from tests.conftest import FakeBackend, FakeRetriever


def test_crisis_short_circuits_llm():
    be = FakeBackend()
    out = MindGuidePipeline(be, FakeRetriever()).answer("I want to kill myself")
    assert out.route == "crisis" and "988" in out.answer and be.calls == []


def test_low_retrieval_score_abstains_without_llm():
    be = FakeBackend()
    out = MindGuidePipeline(be, FakeRetriever(score=0.2)).answer("What is the capital of Australia?")
    assert out.route == "abstain" and be.calls == []


def test_citations_mapped_and_invalid_tracked():
    out = MindGuidePipeline(FakeBackend(), FakeRetriever()).answer("What is anxiety?", top_k=5)
    assert out.route == "answer"
    assert [c["n"] for c in out.citations] == [1, 2]
    assert out.invalid_citations == [7]
    assert out.citations[0]["url"].startswith("https://")


def test_sensitive_topic_gets_resource_footer():
    out = MindGuidePipeline(FakeBackend(), FakeRetriever()).answer("What are warning signs of suicide?")
    assert out.safety_level == "sensitive" and "988" in out.answer


def test_no_rag_mode():
    be = FakeBackend("Anxiety is common.")
    out = MindGuidePipeline(be, None).answer("What is anxiety?", use_rag=False)
    assert out.route == "answer" and out.retrieved == [] and len(be.calls[0]) == 2
