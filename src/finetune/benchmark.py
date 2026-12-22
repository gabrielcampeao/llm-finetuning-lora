"""Check for catastrophic forgetting with EleutherAI's lm-evaluation-harness.

`evaluate.py` answers "did the model learn my task?". This module answers the other
half: "did it get worse at everything else?". It runs the same public benchmarks on
the base model and on base + adapter, and compares the answers question by question.

A short run cannot show that nothing was lost. The range in the output is the 95%
interval of the change: when it reaches -0.09, a loss of 9 points is still possible.

lm-evaluation-harness is the open source tool behind the Hugging Face Open LLM
Leaderboard, and it loads LoRA adapters directly through its `peft=` argument.

Usage (install the optional extra first: pip install -r requirements-eval.txt):
    python -m finetune.benchmark --base HuggingFaceTB/SmolLM2-135M \
        --adapter outputs/smollm-support-lora --tasks arc_easy,piqa
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from finetune.infer import base_adapter_of, is_full_model
from finetune.metrics import Z_95, mcnemar_p_value
from finetune.train import detect_precision

PREFERRED_METRICS = ("acc_norm,none", "acc,none", "exact_match,strict-match")
ALPHA = 0.05


@dataclass
class Row:
    task: str
    metric: str
    n: int
    base: float
    tuned: float
    low: float
    high: float
    p_value: float

    @property
    def delta(self) -> float:
        return self.tuned - self.base

    @property
    def verdict(self) -> str:
        """Return "unclear" when the change could be luck, which is not proof of no change."""
        if self.p_value >= ALPHA:
            return "unclear"
        return "better" if self.delta > 0 else "worse"


def pick_metric(task_result: dict) -> str:
    for m in PREFERRED_METRICS:
        if m in task_result:
            return m
    raise ValueError(f"No known metric in {sorted(task_result)}.")


def change_interval(before: list[float], after: list[float]) -> tuple[float, float]:
    """95% interval for the change in accuracy on the same questions (Agresti and Min, 2005)."""
    n = len(before) + 2
    gained = sum(b < a for b, a in zip(before, after, strict=True)) + 0.5
    lost = sum(b > a for b, a in zip(before, after, strict=True)) + 0.5
    change = (gained - lost) / n
    margin = Z_95 * math.sqrt(gained + lost - (gained - lost) ** 2 / n) / n
    return max(-1.0, change - margin), min(1.0, change + margin)


def compare(base: dict, tuned: dict) -> list[Row]:
    """Compare two lm-eval outputs task by task, matching the questions by their id."""
    rows = []
    for task in sorted(set(base["samples"]) & set(tuned["samples"])):
        metric, _, chosen = pick_metric(base["results"][task]).partition(",")
        before, after = (
            {s["doc_id"]: float(s[metric]) for s in run["samples"][task] if s["filter"] == chosen}
            for run in (base, tuned)
        )
        if before.keys() != after.keys():
            raise ValueError(f"{task}: the two runs answered different questions.")
        first = [before[i] for i in sorted(before)]
        second = [after[i] for i in sorted(before)]
        n = len(first)
        low, high = change_interval(first, second)
        rows.append(
            Row(
                task=task,
                metric=metric,
                n=n,
                base=sum(first) / n,
                tuned=sum(second) / n,
                low=low,
                high=high,
                p_value=mcnemar_p_value(first, second),
            )
        )
    return rows


def format_table(rows: list[Row]) -> str:
    lines = [f"{'task':<14}{'n':>6}{'base':>8}{'tuned':>8}{'change':>9}{'95% range':>19}  verdict"]
    for r in rows:
        span = f"{r.low:+.3f} to {r.high:+.3f}"
        lines.append(
            f"{r.task:<14}{r.n:>6}{r.base:>8.3f}{r.tuned:>8.3f}{r.delta:>+9.3f}{span:>19}"
            f"  {r.verdict}"
        )
    return "\n".join(lines)


def harness_args(base: str, precision: str, adapter: str | None = None) -> str:
    """Model arguments for lm-eval, in the precision this machine runs best.

    A 0.8B model in fp32 does not leave room for the batch on a 4 GB GPU.
    """
    dtype = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}[precision]
    if adapter and is_full_model(adapter):
        base, adapter = adapter, None
    args = f"pretrained={base},dtype={dtype}"
    return f"{args},peft={adapter}" if adapter else args


def run_harness(model_args: str, tasks: list[str], limit: int | None, batch_size: int) -> dict:
    import torch
    from lm_eval import simple_evaluate

    return simple_evaluate(
        model="hf",
        model_args=model_args,
        tasks=tasks,
        limit=limit,
        batch_size=batch_size,
        device="cuda" if torch.cuda.is_available() else "cpu",
        log_samples=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Base vs fine tuned on public benchmarks")
    p.add_argument("--base", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--tasks", default="arc_easy,piqa", help="comma separated lm-eval tasks")
    p.add_argument("--limit", type=int, help="questions per task (default: all of them)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--save", help="optional JSON output path")
    a = p.parse_args()
    under = base_adapter_of(a.adapter)
    if under:
        raise SystemExit(
            f"{a.adapter} was trained on top of {under}, and lm-eval would load it without "
            "that one. The scores would belong to a model nobody uses."
        )

    tasks = [t.strip() for t in a.tasks.split(",") if t.strip()]
    precision = detect_precision()
    base = run_harness(harness_args(a.base, precision), tasks, a.limit, a.batch_size)
    tuned = run_harness(harness_args(a.base, precision, a.adapter), tasks, a.limit, a.batch_size)
    rows = compare(base, tuned)
    print(format_table(rows))
    if a.save:
        payload = [{**asdict(r), "delta": r.delta, "verdict": r.verdict} for r in rows]
        Path(a.save).write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
