"""Preference data loading and the preference metrics."""

import json

import pytest

from finetune.pref_eval import (
    implicit_reward_accuracy,
    mean_margin,
    normalized_accuracy,
    preference_accuracy,
)
from finetune.preferences import load_preferences, parse_preference, to_dpo_row


def test_instruction_format():
    rec = parse_preference({"instruction": "Q", "input": "", "chosen": "A", "rejected": "B"}, 1)
    assert (rec["chosen"], rec["rejected"]) == ("A", "B")


def test_openai_dpo_format():
    rec = parse_preference(
        {
            "input": {"messages": [{"role": "user", "content": "Q?"}]},
            "preferred_output": [{"role": "assistant", "content": "Good"}],
            "non_preferred_output": [{"role": "assistant", "content": "Bad"}],
        },
        1,
    )
    assert rec["instruction"] == "Q?" and rec["chosen"] == "Good" and rec["rejected"] == "Bad"


def test_openai_format_requires_assistant_role():
    with pytest.raises(ValueError, match="role 'assistant'"):
        parse_preference(
            {
                "input": {"messages": [{"role": "user", "content": "Q"}]},
                "preferred_output": [{"role": "user", "content": "x"}],
                "non_preferred_output": [{"role": "assistant", "content": "y"}],
            },
            4,
        )


def test_identical_answers_rejected():
    with pytest.raises(ValueError, match="identical"):
        parse_preference({"instruction": "Q", "chosen": "A", "rejected": " A "}, 2)


def test_missing_rejected():
    with pytest.raises(ValueError, match="chosen and a rejected"):
        parse_preference({"instruction": "Q", "chosen": "A"}, 2)


def test_dpo_row_has_prompt_without_answer():
    row = to_dpo_row(
        {"system": "", "instruction": "Q", "input": "", "chosen": "A", "rejected": "B"}
    )
    assert row["prompt"].endswith("### Response:\n") and row["chosen"] == "A"


def test_shipped_preference_files_load_and_do_not_leak():
    from finetune.quality import find_leakage

    train = load_preferences("data/support_preferences.jsonl")
    test = load_preferences("data/support_preferences_test.jsonl")
    assert len(train) >= 32 and len(test) >= 8
    assert find_leakage(train, test) == []


def test_load_reports_line_number(tmp_path):
    p = tmp_path / "p.jsonl"
    p.write_text(
        json.dumps({"instruction": "Q", "chosen": "A", "rejected": "B"}) + "\n{bad", "utf-8"
    )
    with pytest.raises(ValueError, match="Line 2"):
        load_preferences(p)


def test_raw_accuracy_and_margin():
    scores = [(-1.0, -2.0), (-3.0, -1.0)]
    assert preference_accuracy(scores) == 0.5
    assert mean_margin(scores) == pytest.approx(-0.5)


def test_ties_count_as_losses():
    assert preference_accuracy([(-1.0, -1.0)]) == 0.0


def test_raw_sum_is_biased_toward_short_answers():
    # Bug 17: a long correct answer (20 tokens at -0.5 each) loses to a short wrong one
    # (2 tokens at -3 each) on raw sums, but wins once normalized per token.
    scores, lengths = [(-10.0, -6.0)], [(20, 2)]
    assert preference_accuracy(scores) == 0.0
    assert normalized_accuracy(scores, lengths) == 1.0


def test_implicit_reward_cancels_length():
    # Policy and reference score the same tokens, so length cancels out:
    # chosen gained +0.5 over the reference, rejected lost 0.2 -> correct.
    policy = [(-10.0, -6.2)]
    reference = [(-10.5, -6.0)]
    assert implicit_reward_accuracy(policy, reference) == 1.0


def test_implicit_reward_requires_matching_lengths():
    with pytest.raises(ValueError):
        implicit_reward_accuracy([(-1.0, -2.0)], [])
