"""Preference data for DPO: one prompt, a preferred answer and a rejected one.

Two formats are accepted:

* **Instruction format** (this project): ``{"instruction", "input", "chosen", "rejected"}``
  plus an optional ``system``.
* **OpenAI DPO format**: ``{"input": {"messages": [...]}, "preferred_output":
  [{"role": "assistant", ...}], "non_preferred_output": [...]}``, as used by the
  OpenAI fine tuning API for its DPO method.

Both become ``{"system", "instruction", "input", "chosen", "rejected"}``.
"""

from __future__ import annotations

import json
from pathlib import Path

from finetune.data import _text, build_prompt, parse_record


def _assistant_text(value: object, lineno: int, field: str) -> str:
    if not isinstance(value, list) or len(value) != 1 or not isinstance(value[0], dict):
        raise ValueError(f"Line {lineno}: '{field}' must hold exactly one assistant message.")
    if value[0].get("role") != "assistant":
        raise ValueError(f"Line {lineno}: '{field}' message must have role 'assistant'.")
    return _text(value[0].get("content"))


def parse_preference(rec: object, lineno: int) -> dict[str, str]:
    if not isinstance(rec, dict):
        raise ValueError(f"Line {lineno}: expected a JSON object, got {type(rec).__name__}.")
    if "preferred_output" in rec:  # OpenAI DPO format
        chosen = _assistant_text(rec["preferred_output"], lineno, "preferred_output")
        rejected = _assistant_text(rec.get("non_preferred_output"), lineno, "non_preferred_output")
        inner = rec.get("input")
        if not isinstance(inner, dict):
            raise ValueError(f"Line {lineno}: 'input' must be an object with 'messages'.")
        messages = [*inner.get("messages", []), {"role": "assistant", "content": chosen}]
        base = parse_record({"messages": messages, "system": inner.get("system")}, lineno)
    else:
        chosen, rejected = _text(rec.get("chosen")), _text(rec.get("rejected"))
        base = parse_record({**rec, "output": chosen or "x"}, lineno)
    if not chosen.strip() or not rejected.strip():
        raise ValueError(f"Line {lineno}: both a chosen and a rejected answer are required.")
    if chosen.strip() == rejected.strip():
        raise ValueError(f"Line {lineno}: chosen and rejected answers are identical.")
    out = {k: base[k] for k in ("system", "instruction", "input")}
    return {**out, "chosen": chosen, "rejected": rejected}


def load_preferences(path: str | Path) -> list[dict[str, str]]:
    records = []
    with Path(path).open(encoding="utf-8-sig") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Line {lineno}: invalid JSON ({exc.msg}).") from exc
            records.append(parse_preference(rec, lineno))
    if not records:
        raise ValueError("Preference dataset is empty.")
    return records


def to_dpo_row(record: dict) -> dict[str, str]:
    """The three fields TRL's DPOTrainer expects. TRL appends EOS to both answers."""
    return {
        "prompt": build_prompt(record),
        "chosen": record["chosen"],
        "rejected": record["rejected"],
    }
