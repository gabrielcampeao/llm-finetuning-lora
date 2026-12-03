"""Draw the project logo: a frozen weight matrix plus two thin LoRA matrices.

Usage:
    python scripts/make_logo.py docs/images
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

INK, MUTED = "#191919", "#6b6b6b"
FROZEN_BG, FROZEN_CELL = "#e4e7ec", "#c4cad3"
BLUE, ORANGE = "#257de0", "#f47230"


def rounded(ax, x, y, w, h, color, r=0.06):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            facecolor=color,
            edgecolor="none",
        )
    )


def draw(out: Path) -> None:
    fig = plt.figure(figsize=(8, 2), dpi=200)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 2)
    ax.axis("off")

    # W: the big frozen matrix, drawn as a grid of identical gray cells
    rounded(ax, 0.2, 0.3, 1.4, 1.4, FROZEN_BG, r=0.12)
    for i in range(4):
        for j in range(4):
            rounded(ax, 0.33 + j * 0.32, 0.43 + i * 0.32, 0.24, 0.24, FROZEN_CELL, r=0.04)

    # plus sign
    rounded(ax, 1.78, 0.96, 0.26, 0.08, INK, r=0.04)
    rounded(ax, 1.87, 0.87, 0.08, 0.26, INK, r=0.04)

    # B (tall and thin) and A (wide and thin): the only trainable parts
    rounded(ax, 2.2, 0.3, 0.2, 1.4, BLUE, r=0.1)
    rounded(ax, 2.5, 1.5, 0.8, 0.2, ORANGE, r=0.1)

    ax.text(3.65, 1.02, "LoRA", fontsize=34, fontweight="bold", color=INK, va="center")
    ax.text(5.14, 1.02, "Tune", fontsize=34, fontweight="bold", color=BLUE, va="center")
    ax.text(
        3.68, 0.45, "Parameter efficient LLM fine tuning", fontsize=12, color=MUTED, va="center"
    )

    for ext in ("svg", "png"):
        fig.savefig(out / f"logo.{ext}", transparent=True)
    plt.close(fig)


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/images")
    target.mkdir(parents=True, exist_ok=True)
    draw(target)
    print(f"Logo written to {target}")
