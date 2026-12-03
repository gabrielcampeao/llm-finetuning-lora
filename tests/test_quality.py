"""Dataset quality checks: size, duplicates and train/test leakage."""

from finetune.data import load_jsonl, main
from finetune.quality import dataset_report, find_leakage


def rec(instruction, output="x", input_="", system=""):
    return {"system": system, "instruction": instruction, "input": input_, "output": output}


def test_duplicates_ignore_case_and_spacing():
    report = dataset_report([rec("Hi  there"), rec("hi there"), rec("other")], min_examples=1)
    assert report.duplicate_prompts == 1
    assert any("duplicate" in w for w in report.warnings)


def test_same_instruction_different_input_is_not_duplicate():
    report = dataset_report([rec("Cancel?", input_="#1"), rec("Cancel?", input_="#2")], 1)
    assert report.duplicate_prompts == 0


def test_small_dataset_warns():
    assert any("only 2 examples" in w for w in dataset_report([rec("a"), rec("b")], 32).warnings)


def test_clean_dataset_has_no_warnings():
    assert dataset_report([rec("a"), rec("b")], min_examples=2).warnings == []


def test_answer_length_stats():
    report = dataset_report([rec("a", "one"), rec("b", "one two three")], 1)
    assert report.answer_words_median == 2
    assert report.answer_words_max == 3


def test_leakage_positions_are_one_based():
    assert find_leakage([rec("a"), rec("b")], [rec("c"), rec("B")]) == [2]


def test_no_leakage():
    assert find_leakage([rec("a")], [rec("b")]) == []


def test_shipped_data_meets_minimum_and_does_not_leak():
    train = load_jsonl("data/support_sample.jsonl")
    test = load_jsonl("data/support_test.jsonl")
    assert len(train) >= 32  # Amazon Bedrock minimum for Claude 3 Haiku
    assert dataset_report(train).duplicate_prompts == 0
    assert find_leakage(train, test) == []


def test_cli_fails_on_leakage(tmp_path, capsys):
    p = tmp_path / "t.jsonl"
    p.write_text('{"instruction": "How do I reset my password?", "output": "x"}', "utf-8")
    assert main(["data/support_sample.jsonl", "--test", str(p)]) == 1
    assert "also appear in training" in capsys.readouterr().out


def test_cli_passes_on_shipped_data(capsys):
    assert main(["data/support_sample.jsonl", "--test", "data/support_test.jsonl"]) == 0
    assert "no overlap" in capsys.readouterr().out
