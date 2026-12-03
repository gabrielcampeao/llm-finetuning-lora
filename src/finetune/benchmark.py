"""Check for catastrophic forgetting with EleutherAI's lm-evaluation-harness.

`evaluate.py` answers "did the model learn my task?". This module answers the other
half: "did it get worse at everything else?". It runs the same public benchmarks on
the base model and on base + adapter, and reports the change.

lm-evaluation-harness is the open source tool behind the Hugging Face Open LLM
Leaderboard, and it loads LoRA adapters directly through its `peft=` argument.

Usage (install the optional extra first: pip install -r requirements-eval.txt):
    python -m finetune.benchmark --base HuggingFaceTB/SmolLM2-135M \
        --adapter outputs/smollm-support-lora --tasks arc_easy,piqa --limit 200
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

PREFERRED_METRICS = ("acc_norm,none", "acc,none", "exact_match,strict-match")
NOISE_STDERRS = 2.0  # a change smaller than 2 standard errors is treated as noise


@dataclass
class Row:
    task: str
    metric: str
    base: float
    tuned: float
    stderr: float

    @property
    def delta(self) -> float:
        return self.tuned - self.base

    @property
    def verdict(self) -> str:
        """Return "same" unless the change is larger than the measurement noise."""
        if self.stderr > 0 and abs(self.delta) < NOISE_STDERRS * self.stderr:
            return "same"
        return "better" if self.delta > 0 else "worse"


def pick_metric(task_result: dict) -> str:
    for m in PREFERRED_METRICS:
        if m in task_result:
            return m
    raise ValueError(f"No known metric in {sorted(task_result)}.")


def compare(base: dict, tuned: dict) -> list[Row]:
    """Pair up lm-eval `results` dicts for the base and tuned models, task by task."""
    rows = []
    for task in sorted(set(base) & set(tuned)):
        metric = pick_metric(base[task])
        stderr_key = metric.replace(",", "_stderr,", 1)
        stderr = max(
            float(base[task].get(stderr_key, 0) or 0), float(tuned[task].get(stderr_key, 0) or 0)
        )
        rows.append(
            Row(task, metric.split(",")[0], base[task][metric], tuned[task][metric], stderr)
        )
    return rows


def format_table(rows: list[Row]) -> str:
    lines = [f"{'task':<14}{'metric':<10}{'base':>8}{'tuned':>8}{'change':>9}  verdict"]
    for r in rows:
        lines.append(
            f"{r.task:<14}{r.metric:<10}{r.base:>8.3f}{r.tuned:>8.3f}{r.delta:>+9.3f}  {r.verdict}"
        )
    return "\n".join(lines)


def run_harness(model_args: str, tasks: list[str], limit: int | None, batch_size: int) -> dict:
    import torch
    from lm_eval import simple_evaluate

    out = simple_evaluate(
        model="hf",
        model_args=model_args,
        tasks=tasks,
        limit=limit,
        batch_size=batch_size,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    return out["results"]


def main() -> None:
    p = argparse.ArgumentParser(description="Base vs fine tuned on public benchmarks")
    p.add_argument("--base", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--tasks", default="arc_easy,piqa", help="comma separated lm-eval tasks")
    p.add_argument("--limit", type=int, default=200, help="questions per task (None = all)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--save", help="optional JSON output path")
    a = p.parse_args()

    tasks = [t.strip() for t in a.tasks.split(",") if t.strip()]
    common = f"pretrained={a.base},dtype=float32"
    base = run_harness(common, tasks, a.limit, a.batch_size)
    tuned = run_harness(f"{common},peft={a.adapter}", tasks, a.limit, a.batch_size)
    rows = compare(base, tuned)
    print(format_table(rows))
    if a.save:
        payload = [{**asdict(r), "delta": r.delta, "verdict": r.verdict} for r in rows]
        Path(a.save).write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
