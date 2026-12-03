"""Dataset quality checks run before training.

Modeled on the checks hosted fine tuning services run on uploaded files:
OpenAI's data preparation script counts examples, flags missing parts and reports
token statistics, and its API asks that the same data never appear in both the
training and validation files. Amazon Bedrock rejects Claude 3 Haiku datasets
with fewer than 32 lines.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter
from dataclasses import dataclass, field


def _key(record: dict) -> str:
    """Normalized prompt used to detect duplicates and leakage.

    Case and spacing are ignored, so "Hi  there" and "hi there" count as the same.
    """
    raw = " ".join(record.get(k, "") for k in ("system", "instruction", "input"))
    return re.sub(r"\s+", " ", raw).strip().lower()


@dataclass
class DatasetReport:
    n_examples: int
    n_with_input: int
    n_with_system: int
    duplicate_prompts: int
    answer_words_median: float
    answer_words_max: int
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"OK: {self.n_examples} examples ({self.n_with_input} with input, "
            f"{self.n_with_system} with system prompt). Answer length in words: "
            f"median {self.answer_words_median:g}, max {self.answer_words_max}."
        )


def dataset_report(records: list[dict], min_examples: int = 32) -> DatasetReport:
    counts = Counter(_key(r) for r in records)
    duplicates = sum(c - 1 for c in counts.values() if c > 1)
    words = [len(r["output"].split()) for r in records]
    report = DatasetReport(
        n_examples=len(records),
        n_with_input=sum(1 for r in records if r.get("input", "").strip()),
        n_with_system=sum(1 for r in records if r.get("system", "").strip()),
        duplicate_prompts=duplicates,
        answer_words_median=statistics.median(words),
        answer_words_max=max(words),
    )
    if len(records) < min_examples:
        report.warnings.append(
            f"only {len(records)} examples; hosted services require at least "
            f"{min_examples} and results usually improve with a few hundred."
        )
    if duplicates:
        report.warnings.append(
            f"{duplicates} duplicate prompts; duplicates make the model overweight them."
        )
    return report


def find_leakage(train: list[dict], test: list[dict]) -> list[int]:
    """Return the 1 based positions of test examples whose prompt is also in training.

    A test example the model has already seen measures memory, not skill, so any
    overlap makes the evaluation numbers look better than they are.
    """
    seen = {_key(r) for r in train}
    return [i for i, r in enumerate(test, start=1) if _key(r) in seen]
