import pytest

from finetune.evaluate import score
from finetune.metrics import exact_match, normalize, token_f1


def test_normalize():
    assert normalize("  Positive!! ") == "positive"


def test_exact_match_ignores_case_and_punctuation():
    assert exact_match("positive.", "Positive") == 1.0


def test_token_f1_partial_credit():
    assert 0 < token_f1("refund in 7 days", "refund issued within 7 business days") < 1


def test_token_f1_no_overlap():
    assert token_f1("yes", "no") == 0.0


def test_score_averages():
    s = score(["Positive", "x"], ["positive", "Negative"])
    assert s["exact_match"] == pytest.approx(0.5)


def test_score_length_mismatch():
    with pytest.raises(ValueError):
        score(["a"], ["a", "b"])
