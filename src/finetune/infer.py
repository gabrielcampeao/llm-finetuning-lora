"""Run generation with the base model + trained LoRA adapter.

Also provides `load_model` and `generate`, reused by `finetune.evaluate`.

Usage:
    python -m finetune.infer --base TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
        --adapter outputs/tinyllama-support-lora \
        --instruction "Can I cancel an order?" --input "Order #50001, status: picking"
"""

from __future__ import annotations

import argparse
from pathlib import Path

from finetune.data import build_prompt, clean_generation


def base_adapter_of(adapter: str) -> str | None:
    """The SFT adapter a DPO adapter was trained on top of, if any (from stack.json)."""
    import json

    stack = Path(adapter) / "stack.json"
    if not stack.exists():
        return None
    return json.loads(stack.read_text(encoding="utf-8")).get("base_adapter") or None


def is_full_model(path: str) -> bool:
    """True for a folder saved by `method: full`, which holds a whole model."""
    return Path(path, "config.json").exists() and not Path(path, "adapter_config.json").exists()


def load_model(base: str, adapter: str | None, merge: bool = False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(adapter or base)
    if adapter and is_full_model(adapter):
        base, adapter = adapter, None
    model = AutoModelForCausalLM.from_pretrained(
        base, device_map="auto" if torch.cuda.is_available() else None
    )
    if adapter:
        from peft import PeftModel

        # A DPO adapter sits on top of an SFT adapter: merge the SFT one first.
        under = base_adapter_of(adapter)
        if under:
            model = PeftModel.from_pretrained(model, under).merge_and_unload()
        model = PeftModel.from_pretrained(model, adapter)
        if merge:  # fold LoRA weights into the base model: no extra latency at inference
            model = model.merge_and_unload()
    model.eval()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok, model


def stop_token_ids(tokenizer_eos: int | None, model_eos: int | list[int] | None) -> list[int]:
    """Every token id that should end generation, without duplicates.

    Training appends the *tokenizer's* EOS to each answer, so the model learns to
    emit that token. Some checkpoints (Qwen3.5, for example) ship no generation
    config, and generate() then stops only on the EOS from the model config, which
    can be a different token. The model "finishes" its answer and keeps writing.
    Stopping on both fixes it.
    """
    ids: list[int] = []
    for v in [tokenizer_eos, *(model_eos if isinstance(model_eos, list) else [model_eos])]:
        if v is not None and v not in ids:
            ids.append(v)
    return ids


def generate(tok, model, record: dict, max_new_tokens: int = 200) -> str:
    return generate_batch(tok, model, [record], max_new_tokens)[0]


def generate_batch(tok, model, records: list[dict], max_new_tokens: int = 200) -> list[str]:
    """Answer several prompts at once. Needs left padding, which load_model() sets."""
    import torch

    prompts = [build_prompt(r) for r in records]
    inputs = tok(prompts, return_tensors="pt", padding=len(prompts) > 1).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,  # greedy decoding: deterministic, comparable runs
            pad_token_id=tok.eos_token_id if tok.pad_token_id is None else tok.pad_token_id,
            eos_token_id=stop_token_ids(tok.eos_token_id, model.generation_config.eos_token_id),
        )
    new_tokens = out[:, inputs["input_ids"].shape[1] :]
    return [clean_generation(t) for t in tok.batch_decode(new_tokens, skip_special_tokens=True)]


def main() -> None:
    p = argparse.ArgumentParser(description="Inference with a LoRA adapter")
    p.add_argument("--base", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--instruction", required=True)
    p.add_argument("--input", default="")
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--merge", action="store_true", help="Merge the adapter into the base model")
    a = p.parse_args()

    tok, model = load_model(a.base, a.adapter, a.merge)
    print(generate(tok, model, {"instruction": a.instruction, "input": a.input}, a.max_new_tokens))


if __name__ == "__main__":
    main()
