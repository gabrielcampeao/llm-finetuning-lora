"""Draw the project logo in light and dark variants (SVG with text as outlines, plus PNG).

The mark: a grid of faint dots is the frozen weight matrix W. A tall blue bar (B) and
a wide orange bar (A), the two thin LoRA matrices, meet in the corner and form an "L".

Usage:
    python scripts/make_logo.py docs/images [--font-dir path/to/Inter/ttf]

Inter (SIL Open Font License) is used when --font-dir is given; otherwise the
bundled DejaVu Sans. Text is saved as outlines, so the SVG looks the same everywhere.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

BG = "#0b1220"
DOT = "#2a3550"
BLUE, ORANGE = "#3b8cf0", "#f47a3c"
THEMES = {"light": ("#0b1220", "#5b6474"), "dark": ("#f5f7fa", "#9aa3b2")}


def _box(ax, x, y, w, h, color, r, edge="none", lw=0.0):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=color, ec=edge, lw=lw
        )
    )


def draw_mark(ax, x0: float, y0: float, size: float, border: bool = False) -> None:
    # On dark pages the near black tile needs a faint edge to stay visible.
    edge, lw = ("#33405a", 1.6) if border else ("none", 0.0)
    _box(ax, x0, y0, size, size, BG, size * 0.22, edge, lw)
    pad, n = size * 0.2, 5
    step = (size - 2 * pad) / (n - 1)
    for i in range(n):
        for j in range(n):
            ax.add_patch(
                plt.Circle((x0 + pad + j * step, y0 + pad + i * step), size * 0.028, fc=DOT)
            )
    bar = size * 0.11
    # B: tall and thin, down the left column
    _box(ax, x0 + pad - bar / 2, y0 + pad - bar / 2, bar, size - 2 * pad + bar, BLUE, bar / 2)
    # A: wide and thin, along the bottom row
    _box(ax, x0 + pad - bar / 2, y0 + pad - bar / 2, size - 2 * pad + bar, bar, ORANGE, bar / 2)


def fonts(font_dir: str | None) -> tuple[dict, dict]:
    if font_dir:
        bold = Path(font_dir) / "Inter-Bold.ttf"
        reg = Path(font_dir) / "Inter-Regular.ttf"
        if bold.exists() and reg.exists():
            return {"fontproperties": font_manager.FontProperties(fname=bold)}, {
                "fontproperties": font_manager.FontProperties(fname=reg)
            }
    return {"fontweight": "bold"}, {}


def draw(out: Path, theme: str, font_dir: str | None) -> None:
    ink, muted = THEMES[theme]
    bold, regular = fonts(font_dir)
    fig = plt.figure(figsize=(6.4, 1.6), dpi=200)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 6.4)
    ax.set_ylim(0, 1.6)
    ax.set_aspect("equal")
    ax.axis("off")
    draw_mark(ax, 0.15, 0.15, 1.3, border=theme == "dark")
    ax.text(1.8, 0.92, "LoRA Tune", fontsize=36, color=ink, va="center", **bold)
    ax.text(
        1.83,
        0.42,
        "Parameter efficient fine tuning for LLMs",
        fontsize=11.5,
        color=muted,
        va="center",
        **regular,
    )
    suffix = "" if theme == "light" else "-dark"
    for ext in ("svg", "png"):
        fig.savefig(out / f"logo{suffix}.{ext}", transparent=True)
    plt.close(fig)

    # square icon on its own (favicon, social preview, avatar)
    if theme == "light":
        fig = plt.figure(figsize=(2, 2), dpi=256)
        ax = fig.add_axes((0, 0, 1, 1))
        ax.set_xlim(0, 1.3)
        ax.set_ylim(0, 1.3)
        ax.axis("off")
        draw_mark(ax, 0, 0, 1.3)
        for ext in ("svg", "png"):
            fig.savefig(out / f"icon.{ext}", transparent=True)
        plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out", nargs="?", default="docs/images")
    p.add_argument("--font-dir")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams["svg.fonttype"] = "path"
    for theme in THEMES:
        draw(out, theme, a.font_dir)
    print(f"Logo written to {out}")


if __name__ == "__main__":
    main()
