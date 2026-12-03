import json

import pytest

from finetune.data import (
    build_prompt,
    clean_generation,
    load_jsonl,
    main,
    to_prompt_completion,
)


def _write(tmp_path, rows):
    p = tmp_path / "d.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return p


def test_prompt_without_input():
    expected = "### Instruction:\nHi?\n\n### Response:\n"
    assert build_prompt({"instruction": "Hi?", "input": ""}) == expected


def test_prompt_with_input():
    assert "### Input:\nX" in build_prompt({"instruction": "Hi?", "input": "X"})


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


def test_clean_generation_cuts_invented_blocks():
    raw = "Negative\n\n### Instruction:\nClassify again"
    assert clean_generation(raw) == "Negative"


def test_clean_generation_keeps_plain_answer():
    assert clean_generation("  Positive.  ") == "Positive."


def test_to_prompt_completion_has_no_eos():
    row = to_prompt_completion({"instruction": "A", "input": "", "output": "B"})
    assert row == {"prompt": "### Instruction:\nA\n\n### Response:\n", "completion": "B"}


def test_stop_ids_include_tokenizer_eos_qwen35_case():
    # Qwen3.5: training ends answers with <|im_end|> (248046) but the model config
    # only stops on another id. Both must stop generation.
    from finetune.infer import stop_token_ids

    assert stop_token_ids(248046, 248044) == [248046, 248044]


def test_stop_ids_merge_lists_without_duplicates():
    from finetune.infer import stop_token_ids

    assert stop_token_ids(151645, [151645, 151643]) == [151645, 151643]
    assert stop_token_ids(0, None) == [0]


def test_base_adapter_of_reads_stack_file(tmp_path):
    from finetune.infer import base_adapter_of

    assert base_adapter_of(str(tmp_path)) is None
    (tmp_path / "stack.json").write_text('{"base_adapter": "/sft"}', encoding="utf-8")
    assert base_adapter_of(str(tmp_path)) == "/sft"
