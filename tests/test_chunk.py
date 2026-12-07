from mindguide.rag.chunk import chunk_doc, split_words


def test_split_words_overlap():
    text = " ".join(str(i) for i in range(100))
    parts = split_words(text, 40, 10)
    assert parts[0].split()[0] == "0" and parts[1].split()[0] == "30"
    assert parts[-1].split()[-1] == "99"


def test_short_text_single_chunk():
    assert split_words("a b c", 40, 10) == ["a b c"]


def test_chunk_doc_merges_small_sections_and_keeps_metadata():
    doc = {"id": "d", "org": "NIMH", "url": "u", "title": "T", "sections": [
        {"heading": "Intro", "text": "short intro"},
        {"heading": "Body", "text": " ".join(["word"] * 120)},
    ]}
    chunks = chunk_doc(doc, max_words=100, overlap=20, min_words=40)
    assert all(c["doc_id"] == "d" and c["url"] == "u" for c in chunks)
    assert chunks[0]["heading"] == "Intro"  # small intro merged with following section
    assert "short intro" in chunks[0]["text"]
