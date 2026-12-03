import json

import pytest

from finetune.data import build_prompt, format_example, load_jsonl, main


def _write(tmp_path, rows):
    p = tmp_path / "d.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return p


def test_prompt_without_input():
    expected = "### Instruction:\nHi?\n\n### Response:\n"
    assert build_prompt({"instruction": "Hi?", "input": ""}) == expected


def test_prompt_with_input():
    assert "### Input:\nX" in build_prompt({"instruction": "Hi?", "input": "X"})


def test_format_example_appends_answer_and_eos():
    assert format_example({"instruction": "A", "output": "B"}, eos_token="</s>").endswith("B</s>")


def test_load_valid(tmp_path):
    assert len(load_jsonl(_write(tmp_path, [{"instruction": "a", "output": "b"}]))) == 1


def test_load_missing_field(tmp_path):
    with pytest.raises(ValueError, match="Line 1: missing fields"):
        load_jsonl(_write(tmp_path, [{"instruction": "a"}]))


def test_load_invalid_json(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        load_jsonl(p)


def test_load_empty(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text("\n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_jsonl(p)


def test_sample_dataset_is_valid():
    assert len(load_jsonl("data/support_sample.jsonl")) >= 20


def test_cli_ok(capsys):
    assert main(["data/support_sample.jsonl"]) == 0
    assert "OK:" in capsys.readouterr().out


def test_cli_invalid(tmp_path):
    assert main([str(_write(tmp_path, [{"output": "x"}]))]) == 1
