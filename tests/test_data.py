import json

import pytest

from finetune.data import build_prompt, format_example, load_jsonl


def _write(tmp_path, rows):
    p = tmp_path / "d.jsonl"
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    return p


def test_prompt_sem_input():
    esperado = "### Instrução:\nOi?\n\n### Resposta:\n"
    assert build_prompt({"instruction": "Oi?", "input": ""}) == esperado


def test_prompt_com_input():
    assert "### Contexto:\nX" in build_prompt({"instruction": "Oi?", "input": "X"})


def test_format_example_inclui_resposta_e_eos():
    txt = format_example({"instruction": "A", "output": "B"}, eos_token="</s>")
    assert txt.endswith("B</s>")


def test_load_jsonl_valido(tmp_path):
    p = _write(tmp_path, [{"instruction": "a", "output": "b"}])
    assert len(load_jsonl(p)) == 1


def test_load_jsonl_campo_ausente(tmp_path):
    p = _write(tmp_path, [{"instruction": "a"}])
    with pytest.raises(ValueError, match="campos ausentes"):
        load_jsonl(p)


def test_load_jsonl_json_invalido(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text("{quebrado", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON inválido"):
        load_jsonl(p)


def test_dataset_de_exemplo_e_valido():
    assert len(load_jsonl("data/exemplo_suporte.jsonl")) >= 10
