"""Leitura do dataset JSONL e formatação no padrão de instrução (Alpaca)."""

from __future__ import annotations

import json
from pathlib import Path

REQUIRED_KEYS = ("instruction", "output")

PROMPT_WITH_INPUT = (
    "### Instrução:\n{instruction}\n\n### Contexto:\n{input}\n\n### Resposta:\n"
)
PROMPT_NO_INPUT = "### Instrução:\n{instruction}\n\n### Resposta:\n"


def load_jsonl(path: str | Path) -> list[dict]:
    records = []
    with Path(path).open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Linha {lineno}: JSON inválido ({exc.msg}).") from exc
            missing = [k for k in REQUIRED_KEYS if not str(rec.get(k, "")).strip()]
            if missing:
                raise ValueError(f"Linha {lineno}: campos ausentes {missing}.")
            records.append(rec)
    if not records:
        raise ValueError("Dataset vazio.")
    return records


def build_prompt(record: dict) -> str:
    """Prompt sem a resposta (usado na inferência)."""
    if str(record.get("input", "")).strip():
        return PROMPT_WITH_INPUT.format(instruction=record["instruction"], input=record["input"])
    return PROMPT_NO_INPUT.format(instruction=record["instruction"])


def format_example(record: dict, eos_token: str = "") -> str:
    """Prompt + resposta esperada (usado no treino)."""
    return build_prompt(record) + record["output"] + eos_token
