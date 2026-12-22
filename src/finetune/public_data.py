"""Build a training and a test file from Banking77, a public customer support dataset.

Banking77 (Casanueva et al., 2020, CC BY 4.0) has 13,083 messages that bank customers
sent, each labeled with one of 77 intents. The answer is one fixed phrase, so exact
match is a fair score, and the 3,080 test messages give a narrow confidence interval.

A few test messages also appear in the original training file. They are removed from
training and stay in the test, so the test is the same one other people report.

Choose settings such as the learning rate on validation.jsonl, which comes from the
training file. A setting chosen on the test set makes the test score look better than it is.

Usage:
    python -m finetune.public_data --out outputs/banking77 --per-intent 25
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from finetune.metrics import normalize

DATASET = "PolyAI/banking77"
REVISION = "1846984189f2bc0ac51c6fc3a600fa9e1714e0c6"
INSTRUCTION = "Name the banking intent of the customer message."


def intent_name(label: str) -> str:
    return label.replace("_", " ").strip("? ").lower()


def build_splits(
    train_rows: list[dict],
    test_rows: list[dict],
    names: list[str],
    per_intent: int,
    seed: int,
    validation_per_intent: int = 0,
) -> dict[str, list[dict]]:
    """Return the train, validation and test records, balanced by intent except for the test."""

    def record(row: dict) -> dict:
        return {
            "instruction": INSTRUCTION,
            "input": row["text"].strip(),
            "output": intent_name(names[row["label"]]),
        }

    seen = {normalize(row["text"]) for row in test_rows}
    by_intent: dict[str, list[dict]] = defaultdict(list)
    for row in train_rows:
        key = normalize(row["text"])
        if key not in seen:
            seen.add(key)
            by_intent[intent_name(names[row["label"]])].append(record(row))
    rng = random.Random(seed)
    needed = per_intent + validation_per_intent
    train: list[dict] = []
    validation: list[dict] = []
    for name, records in sorted(by_intent.items()):
        if len(records) < needed:
            raise ValueError(
                f"{name} has only {len(records)} usable messages, not {per_intent} for training "
                f"and {validation_per_intent} for validation (--validation-per-intent)."
            )
        rng.shuffle(records)
        train.extend(records[:per_intent])
        validation.extend(records[per_intent:needed])
    rng.shuffle(train)
    return {"train": train, "validation": validation, "test": [record(row) for row in test_rows]}


def write_splits(out: Path, splits: dict[str, list[dict]]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, records in splits.items():
        lines = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
        (out / f"{name}.jsonl").write_text(lines, encoding="utf-8", newline="\n")


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare the Banking77 train and test files")
    p.add_argument("--out", default="outputs/banking77")
    p.add_argument("--per-intent", type=int, default=25)
    p.add_argument("--validation-per-intent", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    from datasets import load_dataset

    data = load_dataset(DATASET, revision=REVISION)
    names = data["train"].features["label"].names
    splits = build_splits(
        list(data["train"]),
        list(data["test"]),
        names,
        a.per_intent,
        a.seed,
        a.validation_per_intent,
    )
    write_splits(Path(a.out), splits)
    sizes = ", ".join(f"{len(records)} {name}" for name, records in splits.items())
    print(f"{sizes} examples written to {a.out}")


if __name__ == "__main__":
    main()
