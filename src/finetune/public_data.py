"""Build a training and a test file from Banking77, a public customer support dataset.

Banking77 (Casanueva et al., 2020, CC BY 4.0) has 13,083 messages that bank customers
sent, each labeled with one of 77 intents. The answer is one fixed phrase, so exact
match is a fair score, and the 3,080 test messages give a narrow confidence interval.

A few test messages also appear in the original training file. They are removed from
training and stay in the test, so the test is the same one other people report.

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
    train_rows: list[dict], test_rows: list[dict], names: list[str], per_intent: int, seed: int
) -> tuple[list[dict], list[dict]]:
    """Return (train, test) records with the same number of training examples per intent."""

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
    train = []
    for name, records in sorted(by_intent.items()):
        if len(records) < per_intent:
            raise ValueError(f"{name} has only {len(records)} usable examples, not {per_intent}.")
        train.extend(rng.sample(records, per_intent))
    rng.shuffle(train)
    return train, [record(row) for row in test_rows]


def write_splits(out: Path, train: list[dict], test: list[dict]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, records in (("train", train), ("test", test)):
        lines = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
        (out / f"{name}.jsonl").write_text(lines, encoding="utf-8", newline="\n")


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare the Banking77 train and test files")
    p.add_argument("--out", default="outputs/banking77")
    p.add_argument("--per-intent", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    from datasets import load_dataset

    data = load_dataset(DATASET, revision=REVISION)
    names = data["train"].features["label"].names
    train, test = build_splits(list(data["train"]), list(data["test"]), names, a.per_intent, a.seed)
    write_splits(Path(a.out), train, test)
    print(f"{len(train)} training and {len(test)} test examples written to {a.out}")


if __name__ == "__main__":
    main()
