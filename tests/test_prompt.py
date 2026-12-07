from mindguide.rag.prompt import build_messages, cited_sentences, parse_citations
from tests.conftest import FakeRetriever


def test_parse_citations_formats():
    assert parse_citations("A [1]. B [2][3]. C [1, 4].") == [1, 2, 3, 4]
    assert parse_citations("no cites") == []


def test_cited_sentences():
    out = cited_sentences("Anxiety is common and treatable [1]. Short [2]. Uncited sentence here.")
    assert len(out) == 1 and out[0][1] == [1] and out[0][0].startswith("Anxiety is common")


def test_build_messages_rag_includes_numbered_sources():
    hits, _ = FakeRetriever().search("q", 3)
    msgs = build_messages("What is anxiety?", hits)
    assert msgs[0]["role"] == "system" and "ONLY using the numbered sources" in msgs[0]["content"]
    assert "[1] NIMH" in msgs[1]["content"] and "[3] NIMH" in msgs[1]["content"]


def test_build_messages_no_rag():
    msgs = build_messages("What is anxiety?")
    assert msgs[1]["content"] == "What is anxiety?" and "numbered sources" not in msgs[0]["content"]
