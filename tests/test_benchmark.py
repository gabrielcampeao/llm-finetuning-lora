"""Benchmark comparison logic (no lm-eval run needed)."""

import pytest

from finetune.benchmark import Row, compare, format_table, pick_metric


def test_pick_metric_prefers_normalized_accuracy():
    assert pick_metric({"acc,none": 0.5, "acc_norm,none": 0.6}) == "acc_norm,none"


def test_pick_metric_unknown():
    with pytest.raises(ValueError):
        pick_metric({"bleu": 1.0})


def test_compare_pairs_tasks_and_uses_largest_stderr():
    base = {"arc_easy": {"acc_norm,none": 0.50, "acc_norm_stderr,none": 0.02}}
    tuned = {"arc_easy": {"acc_norm,none": 0.48, "acc_norm_stderr,none": 0.03}}
    (row,) = compare(base, tuned)
    assert row.task == "arc_easy" and row.metric == "acc_norm"
    assert row.stderr == pytest.approx(0.03)
    assert row.delta == pytest.approx(-0.02)


def test_small_change_is_noise():
    assert Row("t", "acc", 0.50, 0.48, stderr=0.03).verdict == "same"


def test_big_drop_is_forgetting():
    assert Row("t", "acc", 0.60, 0.40, stderr=0.03).verdict == "worse"


def test_big_gain_is_better():
    assert Row("t", "acc", 0.40, 0.60, stderr=0.03).verdict == "better"


def test_tasks_missing_on_one_side_are_skipped():
    assert compare({"a": {"acc,none": 1.0}}, {"b": {"acc,none": 1.0}}) == []


def test_table_shows_sign_and_verdict():
    table = format_table([Row("piqa", "acc", 0.6, 0.55, 0.01)])
    assert "-0.050" in table and "worse" in table
