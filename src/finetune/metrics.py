"""Lightweight, dependency-free metrics for comparing predictions to references."""

from __future__ import annotations

import math
import re
import string

Z_95 = 1.959963984540054


def normalize(text: str) -> str:
    """Lowercase, strip punctuation and collapse whitespace."""
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", text).strip()


def exact_match(prediction: str, reference: str) -> float:
    return float(normalize(prediction) == normalize(reference))


def token_f1(prediction: str, reference: str) -> float:
    """SQuAD-style token overlap F1: partial credit for free-text answers."""
    pred, ref = normalize(prediction).split(), normalize(reference).split()
    if not pred or not ref:
        return float(pred == ref)
    common = sum(min(pred.count(t), ref.count(t)) for t in set(pred))
    if common == 0:
        return 0.0
    precision, recall = common / len(pred), common / len(ref)
    return 2 * precision * recall / (precision + recall)


def wilson_interval(hits: float, total: int) -> tuple[float, float]:
    """95% confidence interval for a success rate, reliable for small samples and near 0 or 1."""
    if total <= 0 or not 0 <= hits <= total:
        raise ValueError(f"Invalid counts: {hits} of {total}.")
    rate = hits / total
    scale = 1 + Z_95**2 / total
    center = (rate + Z_95**2 / (2 * total)) / scale
    margin = Z_95 * math.sqrt(rate * (1 - rate) / total + Z_95**2 / (4 * total**2)) / scale
    # Rounding can leave the end a hair inside 0 or 1, and then the range misses the score.
    low = 0.0 if hits == 0 else max(0.0, center - margin)
    high = 1.0 if hits == total else min(1.0, center + margin)
    return low, high


def mcnemar_p_value(first: list[float], second: list[float]) -> float:
    """Exact p value for two models scored 0 or 1 on the same questions.

    Questions both models got right or both got wrong say nothing about which one is
    better. Only the ones where they differ count, and with equal models each of those
    is a coin flip.
    """
    pairs = list(zip(first, second, strict=True))
    wins = sum(a < b for a, b in pairs)
    losses = sum(a > b for a, b in pairs)
    changed = wins + losses
    tail = sum(math.comb(changed, k) for k in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / 2**changed)
