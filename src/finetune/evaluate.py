"""Compare the base model with one or more adapters on a JSONL test set.

Every score comes with its 95% interval. A test with a handful of questions gives a
wide one, and then a better score can be luck. The p value compares each adapter with
the base model question by question. With several adapters, each pair gets its own test:
two that both beat the base model can still be equally good.

Usage:
    python -m finetune.evaluate --base HuggingFaceTB/SmolLM2-135M \
        --adapter outputs/smollm-banking77-lora --data outputs/banking77/test.jsonl
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

from finetune.data import build_prompt, load_jsonl
from finetune.metrics import exact_match, mcnemar_p_value, token_f1, wilson_interval


def score(predictions: list[str], references: list[str]) -> dict[str, float]:
    n = len(references)
    if n == 0 or len(predictions) != n:
        raise ValueError("predictions and references must be non-empty and the same length.")
    hits = sum(map(exact_match, predictions, references))
    low, high = wilson_interval(hits, n)
    return {
        "n": n,
        "exact_match": hits / n,
        "exact_match_low": low,
        "exact_match_high": high,
        "token_f1": sum(map(token_f1, predictions, references)) / n,
    }


def answer_all(
    base: str, adapter: str | None, records: list[dict], max_new_tokens: int, batch_size: int
) -> list[str]:
    """Answer every record, grouping prompts of similar length to waste less padding."""
    from finetune.infer import generate_batch, load_model

    tok, model = load_model(base, adapter)
    order = sorted(range(len(records)), key=lambda i: len(build_prompt(records[i])))
    answers = [""] * len(records)
    for start in range(0, len(order), batch_size):
        batch = order[start : start + batch_size]
        outputs = generate_batch(tok, model, [records[i] for i in batch], max_new_tokens)
        for i, output in zip(batch, outputs, strict=True):
            answers[i] = output
    return answers


def label_adapters(adapters: list[str]) -> list[str]:
    if len(adapters) == 1:
        return ["fine-tuned"]
    names = [Path(a).name for a in adapters]
    if len({"base", *names}) != len(names) + 1:
        raise SystemExit(f"Two adapters have the same name, or one is called base: {names}")
    return names


def p_text(p: float) -> str:
    return f"{p:.4f}" if p >= 0.0001 else "<0.0001"


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate base vs. fine-tuned model")
    p.add_argument("--base", required=True)
    p.add_argument("--adapter", action="append", required=True, help="repeatable")
    p.add_argument("--data", required=True)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--save", help="Optional path to write scores and predictions as JSON")
    a = p.parse_args()
    if a.batch_size < 1:
        p.error("--batch-size must be at least 1")

    labels = label_adapters(a.adapter)
    records = load_jsonl(a.data)
    refs = [r["output"] for r in records]
    results: dict[str, dict] = {}
    hits: dict[str, list[float]] = {}
    width = max(12, *(len(label) + 2 for label in labels))
    print(f"{len(records)} questions")
    print(f"{'model':<{width}}{'exact_match':>12}{'95% interval':>18}{'token_f1':>10}{'p':>9}")
    for label, adapter in zip(["base", *labels], [None, *a.adapter], strict=True):
        preds = answer_all(a.base, adapter, records, a.max_new_tokens, a.batch_size)
        row: dict = score(preds, refs)
        interval = f"{row['exact_match_low']:.3f} to {row['exact_match_high']:.3f}"
        hits[label] = list(map(exact_match, preds, refs))
        against_base = ""
        if adapter is not None:
            row["p_vs_base"] = mcnemar_p_value(hits["base"], hits[label])
            against_base = p_text(row["p_vs_base"])
        print(
            f"{label:<{width}}{row['exact_match']:>12.3f}{interval:>18}"
            f"{row['token_f1']:>10.3f}{against_base:>9}"
        )
        results[label] = {**row, "predictions": preds}
    for first, second in combinations(labels, 2):
        change = results[second]["exact_match"] - results[first]["exact_match"]
        p_pair = p_text(mcnemar_p_value(hits[first], hits[second]))
        print(f"{second} against {first}: {change:+.3f}, p = {p_pair}")
    if a.save:
        Path(a.save).write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
