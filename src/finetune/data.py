"""Load JSONL training data, validate it and render it with a prompt template.

Two input formats are accepted, so data prepared for a hosted fine tuning service
can be reused without conversion:

* **Instruction format** (Alpaca): ``{"instruction", "input", "output"}``
* **Chat format** (OpenAI and Amazon Bedrock style): ``{"messages": [...]}`` with an
  optional ``system`` field or ``system`` role message

Both are normalized into one internal record:
``{"system", "instruction", "input", "output"}``.

Run as a CLI to check a dataset before spending GPU time:
    python -m finetune.data data/support_sample.jsonl --test data/support_test.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from finetune.quality import dataset_report, find_leakage

FIELDS = ("system", "instruction", "input", "output")
REQUIRED_KEYS = ("instruction", "output")

SYSTEM_BLOCK = "### System:\n{system}\n\n"
PROMPT_WITH_INPUT = "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n"
PROMPT_NO_INPUT = "### Instruction:\n{instruction}\n\n### Response:\n"

STOP_MARKER = "\n###"


def _text(value: object) -> str:
    """Normalize a field to text: a number like 77123 must be trained as "77123"."""
    return "" if value is None else str(value)


def _from_messages(rec: dict, lineno: int) -> dict[str, str]:
    """Convert a single turn chat record into the internal record."""
    messages = rec["messages"]
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        raise ValueError(f"Line {lineno}: 'messages' must be a list of objects.")
    system = _text(rec.get("system"))
    turns = []
    for m in messages:
        role, content = m.get("role"), _text(m.get("content"))
        if role == "system":
            system = content
        elif role in ("user", "assistant"):
            turns.append((role, content))
        else:
            raise ValueError(f"Line {lineno}: unknown role {role!r}.")
    if [r for r, _ in turns] != ["user", "assistant"]:
        raise ValueError(
            f"Line {lineno}: expected exactly one user turn followed by one assistant "
            "turn (multi turn chats are not supported yet)."
        )
    return {"system": system, "instruction": turns[0][1], "input": "", "output": turns[1][1]}


def parse_record(rec: object, lineno: int) -> dict[str, str]:
    """Validate one decoded JSON line and return the internal record."""
    if not isinstance(rec, dict):
        raise ValueError(f"Line {lineno}: expected a JSON object, got {type(rec).__name__}.")
    if "messages" in rec:
        out = _from_messages(rec, lineno)
    else:
        out = {k: _text(rec.get(k)) for k in FIELDS}
    missing = [k for k in REQUIRED_KEYS if not out[k].strip()]
    if missing:
        raise ValueError(f"Line {lineno}: missing fields {missing}.")
    return out


def load_jsonl(path: str | Path) -> list[dict[str, str]]:
    """Load and validate every record; errors name the offending line."""
    records = []
    with Path(path).open(encoding="utf-8-sig") as fh:  # utf-8-sig tolerates a BOM
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Line {lineno}: invalid JSON ({exc.msg}).") from exc
            records.append(parse_record(rec, lineno))
    if not records:
        raise ValueError("Dataset is empty.")
    return records


def build_prompt(record: dict) -> str:
    """Prompt without the answer (used at inference time)."""
    head = SYSTEM_BLOCK.format(system=record["system"]) if record.get("system") else ""
    if _text(record.get("input")).strip():
        body = PROMPT_WITH_INPUT.format(instruction=record["instruction"], input=record["input"])
    else:
        body = PROMPT_NO_INPUT.format(instruction=record["instruction"])
    return head + body


def clean_generation(text: str) -> str:
    """Cut the answer at the first template marker.

    Small or undertrained models often ignore EOS and start inventing a new
    "### Instruction:" block. Everything after the first line starting with "###"
    is not part of the answer, so it is dropped (the same idea as stop sequences
    in production APIs).
    """
    return text.split(STOP_MARKER, 1)[0].strip()


def to_prompt_completion(record: dict) -> dict[str, str]:
    """Split a record into the two fields TRL expects for completion only training.

    TRL tokenizes both fields together, sets the prompt labels to -100 (ignored by the
    loss) and appends the EOS token to the completion, so we must not add EOS here.
    """
    return {"prompt": build_prompt(record), "completion": record["output"]}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m finetune.data", description="Check a dataset")
    p.add_argument("train", help="training JSONL file")
    p.add_argument("--test", help="held out JSONL file to check for leakage")
    p.add_argument("--min-examples", type=int, default=32, help="warn below this size")
    a = p.parse_args(argv)

    try:
        train = load_jsonl(a.train)
        test = load_jsonl(a.test) if a.test else []
    except (ValueError, OSError) as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 1

    report = dataset_report(train, min_examples=a.min_examples)
    print(report.summary())
    for w in report.warnings:
        print(f"WARNING: {w}")

    if test:
        leaked = find_leakage(train, test)
        if leaked:
            print(f"ERROR: {len(leaked)} test examples also appear in training: {leaked}")
            return 1
        print(f"OK: no overlap between {len(train)} training and {len(test)} test examples.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
