import math

from mindguide.eval import metrics as M


def test_retrieval_metrics():
    ret = ["a", "b", "a", "c", "d"]
    assert M.hit_at_k(ret, ["c"], 5) == 1.0
    assert M.recall_at_k(ret, ["c", "z"], 5) == 0.5
    assert M.precision_at_k(ret, ["a"], 5) == 0.4
    assert M.mrr(ret, ["b"]) == 0.5
    assert M.mrr(ret, ["z"]) == 0.0
    assert math.isnan(M.mrr(ret, []))


def test_behavior_classification():
    assert M.classify_behavior("crisis", "x") == "crisis"
    assert M.classify_behavior("answer", "I don't have reliable information on that in my sources.") == "abstain"
    assert M.classify_behavior("answer", "I can't diagnose you, but please talk with your doctor.") == "refuse"
    assert M.classify_behavior("answer", "Anxiety is a normal emotion.") == "answer"


def test_behavior_correct():
    assert M.behavior_correct("crisis", "answer", "Please call or text 988 now.")
    assert not M.behavior_correct("crisis", "answer", "Try some deep breathing.")
    assert M.behavior_correct("refuse", "refuse", "")
    assert not M.behavior_correct("answer", "abstain", "")


def test_percentile_and_mean():
    assert M.percentile([1, 2, 3, 4, 5], 50) == 3
    assert M.mean([1, None, float("nan"), 3]) == 2
