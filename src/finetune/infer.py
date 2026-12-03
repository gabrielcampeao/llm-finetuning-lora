"""Run generation with the base model + trained LoRA adapter.

Also provides `load_model` and `generate`, reused by `finetune.evaluate`.

Usage:
    python -m finetune.infer --base TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
        --adapter outputs/tinyllama-support-lora \
        --instruction "Can I cancel an order?" --input "Order #50001, status: picking"
"""

from __future__ import annotations

import argparse

from finetune.data import build_prompt, clean_generation


def load_model(base: str, adapter: str | None, merge: bool = False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(adapter or base)
    model = AutoModelForCausalLM.from_pretrained(
        base, device_map="auto" if torch.cuda.is_available() else None
    )
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
        if merge:  # fold LoRA weights into the base model: no extra latency at inference
            model = model.merge_and_unload()
    model.eval()
    return tok, model


def generate(tok, model, record: dict, max_new_tokens: int = 200) -> str:
    import torch

    inputs = tok(build_prompt(record), return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,  # greedy decoding: deterministic, comparable runs
            pad_token_id=tok.eos_token_id,
        )
    new_tokens = out[0][inputs["input_ids"].shape[1] :]
    return clean_generation(tok.decode(new_tokens, skip_special_tokens=True))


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
