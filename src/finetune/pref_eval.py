"""Preference accuracy: does the model rank the chosen answer above the rejected one?

Three ways to score a held out (chosen, rejected) pair, from naive to correct:

1. **Raw**: total log probability of each answer. Biased: every extra token adds a
   negative number, so a long good answer loses to a short bad one (bug 17).
2. **Normalized**: average log probability per token. Removes most of the length
   effect, but still mixes in how "natural" each answer was to begin with.
3. **Implicit reward** (what DPO actually optimizes): how much the model raised each
   answer compared with its *reference* model, log p_model minus log p_reference.
   Both models score the same tokens, so length cancels out. For the SFT adapter the
   reference is the base model. For a DPO adapter it is the SFT model underneath.
   This matches the "rewards/accuracies" that TRL logs during DPO training.

Usage:
    python -m finetune.pref_eval --base HuggingFaceTB/SmolLM2-135M \
        --adapter outputs/smollm-support-lora --adapter outputs/smollm-support-dpo \
        --data data/support_preferences_test.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from finetune.data import build_prompt
from finetune.preferences import load_preferences


def preference_accuracy(scores: list[tuple[float, float]]) -> float:
    """Share of (chosen, rejected) log prob pairs where chosen wins. Ties count as losses."""
    if not scores:
        raise ValueError("No scores to evaluate.")
    return sum(c > r for c, r in scores) / len(scores)


def mean_margin(scores: list[tuple[float, float]]) -> float:
    """Average log prob gap, chosen minus rejected. Bigger = more confident preference."""
    return sum(c - r for c, r in scores) / len(scores)


def normalized_accuracy(scores: list[tuple[float, float]], lengths: list[tuple[int, int]]) -> float:
    """Like preference_accuracy, but on log prob per token."""
    return preference_accuracy(
        [(c / max(lc, 1), r / max(lr, 1)) for (c, r), (lc, lr) in zip(scores, lengths, strict=True)]
    )


def implicit_reward_accuracy(
    policy: list[tuple[float, float]], reference: list[tuple[float, float]]
) -> float:
    """Share of pairs where the chosen answer gained more than the rejected one,
    relative to the reference model."""
    if len(policy) != len(reference) or not policy:
        raise ValueError("policy and reference scores must be non empty and the same length.")
    return preference_accuracy(
        [(pc - rc, pr - rr) for (pc, pr), (rc, rr) in zip(policy, reference, strict=True)]
    )


def completion_length(tok, prompt: str, completion: str) -> int:
    """Number of completion tokens plus EOS, as scored by completion_logprob."""
    n_prompt = len(tok(prompt)["input_ids"])
    return len(tok(prompt + completion)["input_ids"]) - n_prompt + 1


def completion_logprob(model, tok, prompt: str, completion: str) -> float:
    """Sum of log probabilities of the completion tokens (plus EOS) given the prompt."""
    import torch

    prompt_ids = tok(prompt, return_tensors="pt")["input_ids"][0]
    full = tok(prompt + completion, return_tensors="pt")["input_ids"][0]
    eos = torch.tensor([tok.eos_token_id])
    ids = torch.cat([full, eos]).unsqueeze(0).to(model.device)
    with torch.no_grad():
        logits = model(ids).logits[0, :-1].float()
    logprobs = torch.log_softmax(logits, dim=-1)
    targets = ids[0, 1:]
    start = len(prompt_ids) - 1  # first predicted completion token
    picked = logprobs[start:].gather(1, targets[start:].unsqueeze(1))
    return float(picked.sum())


def main() -> None:
    p = argparse.ArgumentParser(description="Preference accuracy on held out pairs")
    p.add_argument("--base", required=True)
    p.add_argument("--adapter", action="append", default=[], help="repeatable")
    p.add_argument("--data", required=True)
    p.add_argument("--save")
    a = p.parse_args()

    from finetune.infer import base_adapter_of, load_model

    pairs = load_preferences(a.data)
    cache: dict[str | None, tuple[list, list]] = {}

    def score(adapter: str | None) -> tuple[list, list]:
        key = str(Path(adapter).resolve()) if adapter else None
        if key not in cache:
            tok, model = load_model(a.base, adapter)
            scores, lengths = [], []
            for r in pairs:
                prompt = build_prompt(r)
                scores.append(
                    (
                        completion_logprob(model, tok, prompt, r["chosen"]),
                        completion_logprob(model, tok, prompt, r["rejected"]),
                    )
                )
                lengths.append(
                    (
                        completion_length(tok, prompt, r["chosen"]),
                        completion_length(tok, prompt, r["rejected"]),
                    )
                )
            cache[key] = (scores, lengths)
        return cache[key]

    results = {}
    print(f"{'model':<30}{'raw':>8}{'per token':>11}{'implicit reward':>17}  reference")
    for adapter in [None, *a.adapter]:
        label = "base" if adapter is None else Path(adapter).name
        scores, lengths = score(adapter)
        row = {
            "raw": preference_accuracy(scores),
            "per_token": normalized_accuracy(scores, lengths),
            "margin": mean_margin(scores),
        }
        ref_label = "-"
        if adapter is not None:
            ref = base_adapter_of(adapter)  # DPO: the SFT adapter; SFT: the base model
            ref_label = Path(ref).name if ref else "base"
            ref_scores = score(ref)[0]
            row["implicit_reward"] = implicit_reward_accuracy(scores, ref_scores)
            gains = [
                (pc - rc, pr - rr) for (pc, pr), (rc, rr) in zip(scores, ref_scores, strict=True)
            ]
            row["mean_gain_chosen"] = sum(g[0] for g in gains) / len(gains)
            row["mean_gain_rejected"] = sum(g[1] for g in gains) / len(gains)
        results[label] = row
        implicit = f"{row['implicit_reward']:.3f}" if "implicit_reward" in row else "-"
        print(f"{label:<30}{row['raw']:>8.3f}{row['per_token']:>11.3f}{implicit:>17}  {ref_label}")
    if a.save:
        Path(a.save).write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
