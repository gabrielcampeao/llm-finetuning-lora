import pytest

from finetune.evaluate import score
from finetune.metrics import (
    exact_match,
    mcnemar_p_value,
    normalize,
    token_f1,
    wilson_interval,
)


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


@pytest.mark.parametrize(
    ("hits", "total", "low", "high"),
    [(5, 10, 0.2366, 0.7634), (3, 6, 0.1876, 0.8124), (0, 10, 0.0, 0.2775), (10, 10, 0.7225, 1.0)],
)
def test_wilson_interval_matches_reference_values(hits, total, low, high):
    assert wilson_interval(hits, total) == pytest.approx((low, high), abs=1e-4)


def test_wilson_interval_always_contains_the_score():
    for total in range(1, 200):
        assert wilson_interval(0, total)[0] == 0
        assert wilson_interval(total, total)[1] == 1


@pytest.mark.parametrize(("hits", "total"), [(0, 0), (3, 2), (-1, 4)])
def test_wilson_interval_rejects_impossible_counts(hits, total):
    with pytest.raises(ValueError):
        wilson_interval(hits, total)


def test_mcnemar_looks_only_at_the_questions_that_changed():
    before = [1.0] * 50 + [1.0] + [0.0] * 9
    after = [1.0] * 50 + [0.0] + [1.0] * 9
    assert mcnemar_p_value(before, after) == pytest.approx(22 / 1024)
    assert mcnemar_p_value(after, before) == pytest.approx(22 / 1024)
    assert mcnemar_p_value(before, before) == 1.0


def test_mcnemar_needs_the_same_questions():
    with pytest.raises(ValueError):
        mcnemar_p_value([1.0], [1.0, 0.0])


def test_score_reports_the_size_and_the_interval():
    s = score(["a", "b", "c", "x", "x", "x"], ["a", "b", "c", "d", "e", "f"])
    assert s["n"] == 6
    assert (s["exact_match_low"], s["exact_match_high"]) == pytest.approx(
        (0.1876, 0.8124), abs=1e-4
    )
