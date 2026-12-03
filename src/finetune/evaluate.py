"""Compare base model vs. fine-tuned model on a JSONL test set.

Usage:
    python -m finetune.evaluate --base TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
        --adapter outputs/tinyllama-support-lora --data data/support_sample.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from finetune.data import load_jsonl
from finetune.metrics import exact_match, token_f1


def score(predictions: list[str], references: list[str]) -> dict[str, float]:
    n = len(references)
    if n == 0 or len(predictions) != n:
        raise ValueError("predictions and references must be non-empty and the same length.")
    return {
        "exact_match": sum(map(exact_match, predictions, references)) / n,
        "token_f1": sum(map(token_f1, predictions, references)) / n,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate base vs. fine-tuned model")
    p.add_argument("--base", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--save", help="Optional path to write scores and predictions as JSON")
    a = p.parse_args()

    from finetune.infer import generate, load_model

    records = load_jsonl(a.data)
    refs = [r["output"] for r in records]
    results = {}
    print(f"{'model':<12}{'exact_match':>14}{'token_f1':>12}")
    for label, adapter in (("base", None), ("fine-tuned", a.adapter)):
        tok, model = load_model(a.base, adapter)
        preds = [generate(tok, model, r, a.max_new_tokens) for r in records]
        s = score(preds, refs)
        results[label] = {**s, "predictions": preds}
        print(f"{label:<12}{s['exact_match']:>14.3f}{s['token_f1']:>12.3f}")
    if a.save:
        Path(a.save).write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
