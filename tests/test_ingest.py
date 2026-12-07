from mindguide.rag.ingest import extract_sections

HTML = """<html><head><title>Anxiety</title></head><body>
<header><nav>Home | Topics | Search the whole website here</nav></header>
<main>
<h1>Anxiety Disorders</h1>
<p>Occasional anxiety is a normal part of life, but anxiety disorders involve more than temporary worry.</p>
<h2>Signs and Symptoms</h2>
<ul><li>Feeling restless, wound-up, or on-edge most days.</li><li>Being easily fatigued and having trouble sleeping.</li></ul>
<div class="share">Share this page on social media platforms</div>
</main>
<footer>Contact us, privacy policy, and accessibility information</footer>
</body></html>"""


def test_extract_sections_drops_boilerplate():
    title, sections = extract_sections(HTML)
    assert title == "Anxiety Disorders"
    text = " ".join(s["text"] for s in sections)
    assert "restless" in text and "normal part of life" in text
    assert "privacy policy" not in text and "social media" not in text and "Search the whole" not in text
    assert [s["heading"] for s in sections] == ["Anxiety Disorders", "Signs and Symptoms"]
