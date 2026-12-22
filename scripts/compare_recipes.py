"""Compare fine tuning recipes on Banking77 with the same data, seeds and test questions.

For each recipe, the learning rate is chosen on the validation file of seed 0. The chosen
rate is then trained on seeds 1 to 5, each with its own training sample, and only those
models see the test set. Finished runs are kept in the output file, so a stopped
experiment continues where it was.

Usage (needs the requirements-eval.txt extra and is meant for a GPU):
    for s in 0 1 2 3 4 5; do
      python -m finetune.public_data --out outputs/banking77/seed$s --seed $s
    done
    python scripts/compare_recipes.py --out docs/recipes_banking77.json
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import shutil
import statistics
import sys
import time
from pathlib import Path

import yaml

from finetune import train
from finetune.data import load_jsonl
from finetune.evaluate import answer_all
from finetune.metrics import Z_95, exact_match

MODEL = "HuggingFaceTB/SmolLM2-135M"
DATA = Path("outputs/banking77")
RUNS = Path("outputs/recipes")
ATTENTION = ["q_proj", "k_proj", "v_proj", "o_proj"]
ALL_LAYERS = [*ATTENTION, "gate_proj", "up_proj", "down_proj"]
LORA_RATES = [2e-4, 6e-4, 2e-3, 6e-3]
FULL_RATES = [2e-5, 6e-5, 2e-4, 6e-4]
SEEDS = [1, 2, 3, 4, 5]
T_95 = 2.776  # Student t for 5 seeds (4 degrees of freedom)
TRAINING = {
    "batch_size": 16,
    "gradient_accumulation_steps": 1,
    "group_by_length": True,
    "save_each_epoch": False,
}
MAX_SEQ_LENGTH = 192

# Without dropout PEFT reuses the frozen layer's output in DoRA, which makes a step faster.
LORA = {"r": 16, "alpha": 32, "dropout": 0.0}
BASELINE = "attention, rank 16"
RECIPES: dict[str, dict] = {
    BASELINE: {"lora": {**LORA, "target_modules": ATTENTION}},
    "attention, rank 42": {"lora": {**LORA, "r": 42, "alpha": 84, "target_modules": ATTENTION}},
    "all layers, rank 16": {"lora": {**LORA, "target_modules": ALL_LAYERS}},
    "all layers, rank 16, DoRA": {"lora": {**LORA, "target_modules": ALL_LAYERS, "use_dora": True}},
    "all layers, rank 128": {"lora": {**LORA, "r": 128, "target_modules": ALL_LAYERS}},
    "all layers, rank 128, rsLoRA": {
        "lora": {**LORA, "r": 128, "target_modules": ALL_LAYERS, "use_rslora": True}
    },
    "full training": {"method": "full"},
}


def train_once(recipe: str, rate: float, seed: int, epochs: int) -> tuple[Path, float]:
    out = RUNS / f"{recipe.replace(', ', '_').replace(' ', '-')}-{rate:g}-seed{seed}"
    config = {
        "model_name": MODEL,
        "dataset_path": (DATA / f"seed{seed}" / "train.jsonl").as_posix(),
        "output_dir": out.as_posix(),
        "max_seq_length": MAX_SEQ_LENGTH,
        "val_split": 0.0,
        "seed": seed,
        "training": {**TRAINING, "epochs": epochs, "learning_rate": rate},
        **RECIPES[recipe],
    }
    out.mkdir(parents=True, exist_ok=True)
    path = out / "recipe.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    before, sys.argv = sys.argv, ["train", "--config", str(path)]
    started = time.perf_counter()
    try:
        train.main()
    finally:
        sys.argv = before
        free_memory()
    return out, time.perf_counter() - started


def free_memory() -> None:
    import torch

    gc.collect()
    torch.cuda.empty_cache()


def grade(model_dir: Path, data: Path) -> str:
    """Return one character per question: 1 for the right intent, 0 for anything else."""
    records = load_jsonl(data)
    answers = answer_all(MODEL, str(model_dir), records, max_new_tokens=12, batch_size=64)
    free_memory()
    return "".join(
        str(int(exact_match(a, r["output"]))) for a, r in zip(answers, records, strict=True)
    )


def next_rate(rates: list[float], scores: dict[str, float]) -> float | None:
    """Return the next of four rates to try, or None when the search is over.

    The two in the middle come first, and then the one beyond the better of them. This
    assumes one peak: the fourth rate lies past the worse one and is left out. A tie goes
    down, because two equal scores of zero mean that both rates were too high.
    """
    first, left, right, last = rates
    for rate in (left, right):
        if f"{rate:g}" not in scores:
            return rate
    edge = last if scores[f"{right:g}"] > scores[f"{left:g}"] else first
    return None if f"{edge:g}" in scores else edge


def classic_baseline(seed: int) -> str:
    """Word and letter counts with a linear SVM: what you get without a language model."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import make_pipeline, make_union
    from sklearn.svm import LinearSVC

    folder = DATA / f"seed{seed}"
    rows, test = load_jsonl(folder / "train.jsonl"), load_jsonl(folder / "test.jsonl")
    model = make_pipeline(
        make_union(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
        ),
        LinearSVC(),
    )
    model.fit([r["input"] for r in rows], [r["output"] for r in rows])
    guesses = model.predict([r["input"] for r in test])
    return "".join(str(int(g == r["output"])) for g, r in zip(guesses, test, strict=True))


def accuracy(hits: str) -> float:
    return hits.count("1") / len(hits)


def paired_change(first: list[str], second: list[str]) -> tuple[float, float, float]:
    """Mean change over the seeds, with an interval for both sources of luck.

    Other questions would give another score, and so would another seed. Leaving the seeds
    out makes the interval so narrow that training noise looks like a better recipe.
    """
    by_seed = [accuracy(b) - accuracy(a) for a, b in zip(first, second, strict=True)]
    by_question = [
        sum(int(b) - int(a) for a, b in zip(before, after, strict=True)) / len(first)
        for before, after in zip(zip(*first, strict=True), zip(*second, strict=True), strict=True)
    ]
    mean = sum(by_seed) / len(by_seed)
    margin = math.hypot(Z_95 * standard_error(by_question), T_95 * standard_error(by_seed))
    return mean, mean - margin, mean + margin


def standard_error(values: list[float]) -> float:
    return statistics.stdev(values) / math.sqrt(len(values))


def summary(results: dict) -> str:
    """Return the results as a Markdown table, each recipe against the baseline."""
    lines = [
        "| Recipe | Learning rate | Accuracy | Each seed | Change from the first row |",
        "|---|---|---|---|---|",
    ]
    reference = [results["test"][BASELINE][str(seed)]["hits"] for seed in SEEDS]
    for name, runs in results["test"].items():
        hits = [runs[str(seed)]["hits"] for seed in SEEDS]
        scores = [accuracy(h) for h in hits]
        rate = results["chosen"].get(name)
        change = ""
        if name != BASELINE:
            mean, low, high = paired_change(reference, hits)
            change = f"{100 * mean:+.1f} ({100 * low:+.1f} to {100 * high:+.1f})"
        lines.append(
            f"| {name} | {'' if rate is None else f'{rate:g}'} | {sum(scores) / len(scores):.1%} | "
            f"{', '.join(f'{s:.1%}' for s in scores)} | {change} |"
        )
    return "\n".join(lines)


def data_fingerprint() -> str:
    files = sorted(DATA.glob("seed*/*.jsonl"))
    if not files:
        raise SystemExit(f"No data in {DATA}. Write it with lora-public-data first.")
    digest = hashlib.sha256()
    for file in files:
        digest.update(file.relative_to(DATA).as_posix().encode() + file.read_bytes())
    return digest.hexdigest()


def load_results(path: Path, epochs: int) -> dict:
    """Read the finished runs, or start empty. Runs made with other settings are refused."""
    rates = {"lora": LORA_RATES, "full": FULL_RATES}
    settings = {
        "model": MODEL,
        "epochs": epochs,
        "training": TRAINING,
        "max_seq_length": MAX_SEQ_LENGTH,
        "recipes": RECIPES,
        "rates": rates,
        "data": data_fingerprint(),
    }
    if not path.exists():
        return {"settings": settings, "validation": {}, "chosen": {}, "test": {}}
    results = json.loads(path.read_text(encoding="utf-8"))
    if results["settings"] != settings:
        raise SystemExit(f"{path} holds runs with other settings. Choose another --out.")
    return results


def save_results(path: Path, results: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(results, indent=1), encoding="utf-8", newline="\n")
    partial.replace(path)


def main() -> None:
    p = argparse.ArgumentParser(description="Compare fine tuning recipes on Banking77")
    p.add_argument("--out", default="docs/recipes_banking77.json")
    p.add_argument("--epochs", type=int, default=5)
    a = p.parse_args()
    out = Path(a.out)
    results = load_results(out, a.epochs)
    for recipe, settings in RECIPES.items():
        scores = results["validation"].setdefault(recipe, {})
        rates = FULL_RATES if settings.get("method") == "full" else LORA_RATES
        while (rate := next_rate(rates, scores)) is not None:
            folder, _ = train_once(recipe, rate, 0, a.epochs)
            hits = grade(folder, DATA / "seed0" / "validation.jsonl")
            shutil.rmtree(folder)
            scores[f"{rate:g}"] = accuracy(hits)
            save_results(out, results)
            print(f"validation | {recipe} | {rate:g} | {accuracy(hits):.3f}", flush=True)
        results["chosen"][recipe] = float(max(scores, key=lambda rate: scores[rate]))
        runs = results["test"].setdefault(recipe, {})
        for seed in SEEDS:
            if str(seed) not in runs:
                folder, seconds = train_once(recipe, results["chosen"][recipe], seed, a.epochs)
                hits = grade(folder, DATA / f"seed{seed}" / "test.jsonl")
                shutil.rmtree(folder)
                runs[str(seed)] = {"seconds": round(seconds, 1), "hits": hits}
                save_results(out, results)
                print(f"test | {recipe} | seed {seed} | {accuracy(hits):.3f}", flush=True)
    classic = results["test"].setdefault("TF-IDF and linear SVM", {})
    for seed in SEEDS:
        classic.setdefault(str(seed), {"hits": classic_baseline(seed)})
    save_results(out, results)
    print(summary(results))


if __name__ == "__main__":
    main()
