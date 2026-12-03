"""Regression tests for bugs found during the full test pass (see docs/TESTING.md)."""

import pytest

from finetune.config import load_config
from finetune.data import load_jsonl, to_prompt_completion

BASE = "model_name: m\ndataset_path: d\noutput_dir: o\n"


def _yaml(tmp_path, text):
    p = tmp_path / "c.yaml"
    p.write_text(text, encoding="utf-8")
    return p


def test_bug_scientific_notation_learning_rate(tmp_path):
    # PyYAML reads "2e-4" (no dot) as the STRING "2e-4", not a float.
    cfg = load_config(_yaml(tmp_path, BASE + "training:\n  learning_rate: 2e-4\n"))
    assert cfg.training.learning_rate == pytest.approx(2e-4)


def test_bug_wrong_type_gives_clear_error(tmp_path):
    with pytest.raises(ValueError, match="lora.r"):
        load_config(_yaml(tmp_path, BASE + "lora:\n  r: sixteen\n"))


def test_bug_yaml_not_a_mapping(tmp_path):
    with pytest.raises(ValueError, match="mapping"):
        load_config(_yaml(tmp_path, "- just\n- a list\n"))


def test_bug_jsonl_with_bom(tmp_path):
    # Windows Notepad and Excel often save UTF-8 files with a BOM.
    p = tmp_path / "d.jsonl"
    p.write_bytes('{"instruction": "a", "output": "b"}\n'.encode("utf-8-sig"))
    assert len(load_jsonl(p)) == 1


def test_bug_jsonl_line_not_an_object(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text('["a", "b"]\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Line 1: expected a JSON object"):
        load_jsonl(p)


def test_bug_numeric_output_becomes_string(tmp_path):
    p = tmp_path / "d.jsonl"
    line = '{"instruction": "Extract the order number.", "output": 77123}\n'
    p.write_text(line, encoding="utf-8")
    row = to_prompt_completion(load_jsonl(p)[0])
    assert row["completion"] == "77123"
