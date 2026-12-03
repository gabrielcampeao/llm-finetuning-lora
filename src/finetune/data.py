"""Read the JSONL dataset and render it with an instruction (Alpaca-style) template.

Run as a CLI to validate a dataset before spending GPU time:
    python -m finetune.data data/support_sample.jsonl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REQUIRED_KEYS = ("instruction", "output")

PROMPT_WITH_INPUT = "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n"
PROMPT_NO_INPUT = "### Instruction:\n{instruction}\n\n### Response:\n"


def load_jsonl(path: str | Path) -> list[dict]:
    """Load and validate records; errors point to the offending line number."""
    records = []
    with Path(path).open(encoding="utf-8-sig") as fh:  # -sig: tolerate a BOM
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Line {lineno}: invalid JSON ({exc.msg}).") from exc
            if not isinstance(rec, dict):
                kind = type(rec).__name__
                raise ValueError(f"Line {lineno}: expected a JSON object, got {kind}.")
            # Normalize values to str: a number like 77123 must be trained as text "77123".
            rec = {k: "" if v is None else str(v) for k, v in rec.items()}
            missing = [k for k in REQUIRED_KEYS if not str(rec.get(k, "")).strip()]
            if missing:
                raise ValueError(f"Line {lineno}: missing fields {missing}.")
            records.append(rec)
    if not records:
        raise ValueError("Dataset is empty.")
    return records


def build_prompt(record: dict) -> str:
    """Prompt without the answer (used at inference time)."""
    if str(record.get("input", "")).strip():
        return PROMPT_WITH_INPUT.format(instruction=record["instruction"], input=record["input"])
    return PROMPT_NO_INPUT.format(instruction=record["instruction"])


STOP_MARKER = "\n###"


def clean_generation(text: str) -> str:
    """Cut the answer at the first template marker.

    Small or undertrained models often ignore EOS and start inventing a new
    "### Instruction:" block. Everything after the first line starting with "###"
    is not part of the answer, so it is dropped (the same idea as stop sequences
    in production APIs).
    """
    return text.split(STOP_MARKER, 1)[0].strip()


def to_prompt_completion(record: dict) -> dict[str, str]:
    """Split a record into the two fields TRL expects for completion-only training.

    TRL tokenizes both fields together, sets the prompt labels to -100 (ignored by the
    loss) and appends the EOS token to the completion, so we must not add EOS here.
    """
    return {"prompt": build_prompt(record), "completion": record["output"]}


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m finetune.data <dataset.jsonl>", file=sys.stderr)
        return 2
    try:
        records = load_jsonl(args[0])
    except (ValueError, OSError) as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 1
    with_input = sum(1 for r in records if str(r.get("input", "")).strip())
    print(f"OK: {len(records)} records ({with_input} with input).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
