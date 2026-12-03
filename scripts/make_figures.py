"""Draw the figures used in the README and docs from real run artifacts.

Usage (after training and evaluating the SmolLM2 example):
    python scripts/make_figures.py outputs/smollm-support-lora/log_history.json \
        docs/eval_results.json docs/images
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"  # validated categorical pair (CVD safe)
INK, MUTED, GRID, AXIS = "#191919", "#6b6b6b", "#e7e7e7", "#c2c2c2"
LIGHT_BLUE, LIGHT_GRAY = "#cce3fd", "#efefef"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": AXIS,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
    }
)


def loss_curve(history_path: Path, out: Path) -> None:
    hist = json.loads(history_path.read_text(encoding="utf-8"))
    train = [(h["epoch"], h["loss"]) for h in hist if "loss" in h]
    evals = [(h["epoch"], h["eval_loss"]) for h in hist if "eval_loss" in h]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.plot(*zip(*train, strict=True), color=BLUE, linewidth=2, label="Training loss (per step)")
    ax.plot(
        *zip(*evals, strict=True),
        color=ORANGE,
        linewidth=2,
        marker="o",
        markersize=7,
        markeredgecolor="white",
        markeredgewidth=2,
        label="Validation loss (per epoch)",
    )
    first, last = evals[0], evals[-1]
    ax.annotate(f"{first[1]:.2f}", first, textcoords="offset points", xytext=(10, -4), color=INK)
    ax.annotate(f"{last[1]:.2f}", last, textcoords="offset points", xytext=(-10, 10), color=INK)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (lower is better)")
    ax.set_title(
        "Loss during fine tuning (SmolLM2 135M, LoRA, CPU)",
        loc="left",
        fontsize=13,
        fontweight="bold",
    )
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + (hi - lo) * 0.25)  # headroom so the legend never covers data
    ax.legend(frameon=False, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(out / "loss_curve.png")
    plt.close(fig)


def eval_comparison(results_path: Path, out: Path) -> None:
    res = json.loads(results_path.read_text(encoding="utf-8"))
    metrics = [("exact_match", "Exact match"), ("token_f1", "Token F1")]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    width = 0.36
    for i, (model, color) in enumerate((("base", BLUE), ("fine-tuned", ORANGE))):
        xs = [j + (i - 0.5) * (width + 0.02) for j in range(len(metrics))]
        vals = [res[model][k] for k, _ in metrics]
        bars = ax.bar(xs, vals, width, color=color, label="Base model" if i == 0 else "Fine tuned")
        for b, v in zip(bars, vals, strict=True):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", color=INK)
    ax.set_xticks(range(len(metrics)), [m for _, m in metrics])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score (0 to 1, higher is better)")
    ax.set_title(
        "Held out test set: base vs fine tuned", loc="left", fontsize=13, fontweight="bold"
    )
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "eval_comparison.png")
    plt.close(fig)


def _box(ax, x, y, w, h, text, face, edge=AXIS, size=11, bold=False):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=face,
            edgecolor=edge,
            linewidth=1.2,
        )
    )
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=size,
        fontweight="bold" if bold else "normal",
        color=INK,
    )


def lora_diagram(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    ax.text(
        5,
        4.85,
        "LoRA: freeze the big matrix, train two thin ones",
        ha="center",
        fontsize=14,
        fontweight="bold",
    )
    _box(ax, 0.3, 1.6, 2.8, 2.6, "W\nfrozen\n(d x k)\n\nmillions of\nweights", LIGHT_GRAY)
    ax.text(3.45, 2.9, "+", fontsize=26, ha="center", va="center")
    _box(ax, 3.9, 1.6, 0.7, 2.6, "B\n(d x r)", LIGHT_BLUE, BLUE)
    ax.text(4.85, 2.9, "x", fontsize=18, ha="center", va="center")
    _box(ax, 5.15, 3.3, 2.6, 0.7, "A  (r x k)", LIGHT_BLUE, BLUE)
    ax.text(6.45, 2.4, "only A and B\nare trained", ha="center", fontsize=11, color=BLUE)
    ax.text(8.0, 2.9, "=", fontsize=26, ha="center", va="center")
    _box(ax, 8.4, 1.6, 1.4, 2.6, "W'\nadapted\nmodel", "#fde3d6", ORANGE)
    ax.text(
        5,
        0.7,
        "With d = k = 4096 and r = 16:  W has 16.7 M weights,  A + B have 131 K  (0.8 %)",
        ha="center",
        fontsize=11,
        color=MUTED,
    )
    fig.tight_layout()
    fig.savefig(out / "lora_diagram.png")
    plt.close(fig)


def loss_masking(out: Path) -> None:
    prompt = [
        "###",
        "Instruction:",
        "Classify",
        "the",
        "sentiment.",
        "###",
        "Input:",
        "Loved",
        "it!",
        "###",
        "Response:",
    ]
    answer = ["Positive", "</s>"]
    fig, ax = plt.subplots(figsize=(10, 2.8))
    ax.axis("off")
    ax.set_xlim(0, len(prompt) + len(answer) + 0.5)
    ax.set_ylim(0, 3)
    ax.text(0.1, 2.6, "Which tokens the model learns from", fontsize=13, fontweight="bold")
    for i, tok in enumerate(prompt + answer):
        trained = i >= len(prompt)
        _box(
            ax,
            i + 0.1,
            1.1,
            0.88,
            0.9,
            tok,
            LIGHT_BLUE if trained else LIGHT_GRAY,
            BLUE if trained else AXIS,
            size=8,
        )
        ax.text(
            i + 0.54,
            0.75,
            "learn" if trained else "-100",
            ha="center",
            fontsize=8,
            color=BLUE if trained else MUTED,
        )
    ax.text(
        0.1,
        0.2,
        "Gray: prompt, label -100, ignored by the loss.   "
        "Blue: answer and end token, the only part that is graded.",
        fontsize=10,
        color=MUTED,
    )
    fig.tight_layout()
    fig.savefig(out / "loss_masking.png")
    plt.close(fig)


def model_comparison(files: dict[str, Path], out: Path) -> None:
    """Token F1 before and after fine tuning, one pair of bars per model."""
    names = list(files)
    res = {n: json.loads(f.read_text(encoding="utf-8")) for n, f in files.items()}
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    width = 0.36
    for i, (key, label, color) in enumerate(
        (("base", "Base model", BLUE), ("fine-tuned", "Fine tuned", ORANGE))
    ):
        xs = [j + (i - 0.5) * (width + 0.02) for j in range(len(names))]
        vals = [res[n][key]["token_f1"] for n in names]
        bars = ax.bar(xs, vals, width, color=color, label=label)
        for b, v in zip(bars, vals, strict=True):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", color=INK)
    ax.set_xticks(range(len(names)), names)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Token F1 on held out questions")
    ax.set_title("Same data, two models", loc="left", fontsize=13, fontweight="bold")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "model_comparison.png")
    plt.close(fig)


def benchmark_chart(path: Path, out: Path) -> None:
    """General benchmarks before and after fine tuning, with 2 standard error bars."""
    rows = json.loads(path.read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    width = 0.36
    for i, (key, label, color) in enumerate(
        (("base", "Base model", BLUE), ("tuned", "Fine tuned", ORANGE))
    ):
        xs = [j + (i - 0.5) * (width + 0.02) for j in range(len(rows))]
        vals = [r[key] for r in rows]
        errs = [2 * r["stderr"] for r in rows]
        bars = ax.bar(
            xs,
            vals,
            width,
            color=color,
            label=label,
            yerr=errs,
            error_kw={"ecolor": MUTED, "capsize": 4, "linewidth": 1},
        )
        for b, v, e in zip(bars, vals, errs, strict=True):
            ax.text(b.get_x() + b.get_width() / 2, v + e + 0.02, f"{v:.2f}", ha="center", color=INK)
    labels = [r["task"] + "\n(" + r["verdict"] + ")" for r in rows]
    ax.set_xticks(range(len(rows)), labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy (error bars: 2 standard errors)")
    ax.set_title("Forgetting check: general benchmarks", loc="left", fontsize=13, fontweight="bold")
    ax.legend(frameon=False, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(out / "benchmark_forgetting.png")
    plt.close(fig)


def dpo_idea(path: Path, out: Path) -> None:
    """Average change in log probability after DPO, relative to the SFT model."""
    res = json.loads(path.read_text(encoding="utf-8"))
    dpo = next(v for k, v in res.items() if "dpo" in k)
    vals = [dpo["mean_gain_chosen"], dpo["mean_gain_rejected"]]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.axhline(0, color=AXIS, linewidth=1)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    bars = ax.bar(
        ["Chosen (good) answers", "Rejected (bad) answers"], vals, 0.5, color=[BLUE, ORANGE]
    )
    for b, v in zip(bars, vals, strict=True):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + (0.015 if v >= 0 else -0.03),
            f"{v:+.2f}",
            ha="center",
            va="bottom" if v >= 0 else "top",
            color=INK,
        )
    lo = min(vals + [0]) * 1.5
    ax.set_ylim(lo, max(vals + [0]) * 1.5 + 0.05)
    ax.set_ylabel("Change in log probability\n(after DPO minus before)")
    ax.set_title("What DPO did, on held out pairs", loc="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "dpo_idea.png")
    plt.close(fig)


def pipeline_overview(out: Path) -> None:
    """End to end view: data checks, SFT, DPO, then evaluation."""
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    steps = [
        ("Data checks\nformat, duplicates,\nleakage", "lora-data", LIGHT_GRAY, AXIS),
        ("SFT with\nLoRA / QLoRA", "lora-train", LIGHT_BLUE, BLUE),
        ("DPO on top of\nthe SFT adapter", "lora-dpo", LIGHT_BLUE, BLUE),
        ("Task metrics\nand preference\naccuracy", "lora-eval", "#fde3d6", ORANGE),
        ("Forgetting check\non public\nbenchmarks", "lora-benchmark", "#fde3d6", ORANGE),
    ]
    w, gap = 1.8, 0.4
    for i, (label, cmd, face, edge) in enumerate(steps):
        x = 0.2 + i * (w + gap)
        _box(ax, x, 1.0, w, 1.7, label, face, edge, size=10)
        ax.text(x + w / 2, 0.6, cmd, ha="center", fontsize=9, family="monospace", color=MUTED)
        if i < len(steps) - 1:
            ax.annotate(
                "",
                xy=(x + w + gap - 0.05, 1.85),
                xytext=(x + w + 0.05, 1.85),
                arrowprops={"arrowstyle": "->", "color": INK, "lw": 1.4},
            )
    ax.text(0.2, 3.25, "From raw JSONL to a measured adapter", fontsize=13, weight="bold")
    fig.tight_layout()
    fig.savefig(out / "pipeline_overview.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    history, results, out = (Path(a) for a in sys.argv[1:4])
    out.mkdir(parents=True, exist_ok=True)
    loss_curve(history, out)
    eval_comparison(results, out)
    lora_diagram(out)
    loss_masking(out)
    pipeline_overview(out)
    qwen = results.parent / "eval_results_qwen3.5.json"
    if qwen.exists():
        model_comparison({"SmolLM2 135M": results, "Qwen3.5 0.8B": qwen}, out)
    bench = results.parent / "benchmark_qwen3.5.json"
    if bench.exists():
        benchmark_chart(bench, out)
    prefs = results.parent / "pref_results_smollm.json"
    if prefs.exists():
        dpo_idea(prefs, out)
    print(f"Figures written to {out}")


if __name__ == "__main__":
    main()
