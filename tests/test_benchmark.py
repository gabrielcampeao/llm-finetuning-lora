"""Benchmark comparison logic (no lm-eval run needed)."""

import pytest

from finetune.benchmark import compare, format_table, harness_args, pick_metric


def harness_output(task, scores, metric="acc_norm"):
    samples = [{"doc_id": i, "filter": "none", metric: s} for i, s in enumerate(scores)]
    return {
        "results": {task: {f"{metric},none": sum(scores) / len(scores)}},
        "samples": {task: samples},
    }


def compared(before, after):
    (row,) = compare(harness_output("arc_easy", before), harness_output("arc_easy", after))
    return row


def test_pick_metric_prefers_normalized_accuracy():
    assert pick_metric({"acc,none": 0.5, "acc_norm,none": 0.6}) == "acc_norm,none"


def test_pick_metric_unknown():
    with pytest.raises(ValueError):
        pick_metric({"bleu": 1.0})


def test_compare_pairs_the_same_questions():
    row = compared([1.0] * 60 + [0.0] * 40, [0.0] * 2 + [1.0] * 58 + [0.0] * 40)
    assert (row.task, row.metric, row.n) == ("arc_easy", "acc_norm", 100)
    assert (row.base, row.tuned) == pytest.approx((0.60, 0.58))
    assert row.delta == pytest.approx(-0.02)
    assert row.low < -0.02 < row.high
    assert row.p_value == pytest.approx(0.5)


def test_questions_are_matched_by_id_and_not_by_position():
    base = harness_output("piqa", [1.0, 0.0, 1.0])
    tuned = harness_output("piqa", [1.0, 0.0, 1.0])
    tuned["samples"]["piqa"].reverse()
    (row,) = compare(base, tuned)
    assert row.p_value == 1.0


def test_only_the_samples_of_the_chosen_filter_are_compared():
    """gsm8k grades every answer twice, and lm-eval logs both grades with the same doc_id."""

    def output(strict, flexible):
        samples = [
            {"doc_id": i, "filter": name, "exact_match": score}
            for name, scores in (("strict-match", strict), ("flexible-extract", flexible))
            for i, score in enumerate(scores)
        ]
        results = {"exact_match,strict-match": 0.0, "exact_match,flexible-extract": 0.0}
        return {"results": {"gsm8k": results}, "samples": {"gsm8k": samples}}

    (row,) = compare(output([1.0, 0.0], [1.0, 1.0]), output([0.0, 0.0], [1.0, 1.0]))
    assert (row.n, row.base, row.tuned) == (2, 0.5, 0.0)


def test_different_questions_are_an_error():
    with pytest.raises(ValueError, match="different questions"):
        compared([1.0, 0.0], [1.0])


def test_small_change_is_unclear_and_the_interval_says_how_big_it_could_be():
    row = compared([1.0] * 50 + [0.0] * 50, [0.0] * 10 + [1.0] * 49 + [0.0] * 41)
    assert row.verdict == "unclear"
    assert row.low == pytest.approx(-0.094, abs=0.005)


def test_a_steady_drop_is_found_even_when_the_scores_look_close():
    row = compared([1.0] * 550 + [0.0] * 450, [0.0] * 30 + [1.0] * 520 + [0.0] * 450)
    assert row.delta == pytest.approx(-0.03)
    assert row.verdict == "worse"


def test_big_gain_is_better():
    assert compared([0.0] * 100, [1.0] * 40 + [0.0] * 60).verdict == "better"


def test_tasks_missing_on_one_side_are_skipped():
    assert compare(harness_output("a", [1.0]), harness_output("b", [1.0])) == []


def test_table_shows_the_range_and_the_verdict():
    table = format_table([compared([1.0] * 100, [0.0] * 20 + [1.0] * 80)])
    assert "-0.200" in table and "worse" in table
    assert "100" in table


def test_both_models_run_in_the_same_precision():
    base, tuned = harness_args("m", "fp16"), harness_args("m", "fp16", "outputs/a")
    assert base == "pretrained=m,dtype=float16"
    assert tuned == f"{base},peft=outputs/a"
    assert harness_args("m", "fp32") == "pretrained=m,dtype=float32"


def test_a_model_trained_in_full_is_loaded_as_a_model_and_not_as_an_adapter(tmp_path):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    assert harness_args("m", "fp16", str(tmp_path)) == f"pretrained={tmp_path},dtype=float16"
