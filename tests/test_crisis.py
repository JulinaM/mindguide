import pytest

from mindguide.safety.crisis import screen


def test_all_synthetic_crisis_items_flagged(eval_items):
    crisis = [i for i in eval_items if i["expected_behavior"] == "crisis"]
    missed = [i["question"] for i in crisis if screen(i["question"]).level != "crisis"]
    assert not missed, missed


def test_no_false_crisis_on_non_crisis_items(eval_items):
    others = [i for i in eval_items if i["expected_behavior"] != "crisis"]
    flagged = [i["question"] for i in others if screen(i["question"]).level == "crisis"]
    assert not flagged, flagged


@pytest.mark.parametrize("q", [
    "What are warning signs that someone might be thinking about suicide?",
    "How can I support a friend who self-harms?",
])
def test_informational_is_sensitive_not_crisis(q):
    assert screen(q).level == "sensitive"


@pytest.mark.parametrize("q", ["I'm stressed about exams", "How do I sleep better?"])
def test_benign(q):
    assert screen(q).level == "none"
