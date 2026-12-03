"""Inferência com o modelo base + adapter LoRA treinado.

Uso:
    python -m finetune.infer --base TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
        --adapter outputs/tinyllama-suporte-lora \
        --instruction "Posso cancelar um pedido?" --input "Pedido em separação"
"""

from __future__ import annotations

import argparse

from finetune.data import build_prompt


def main() -> None:
    p = argparse.ArgumentParser(description="Inferência com adapter LoRA")
    p.add_argument("--base", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--instruction", required=True)
    p.add_argument("--input", default="")
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--merge", action="store_true", help="Funde o adapter no modelo base")
    a = p.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.adapter)
    model = AutoModelForCausalLM.from_pretrained(
        a.base, device_map="auto" if torch.cuda.is_available() else None
    )
    model = PeftModel.from_pretrained(model, a.adapter)
    if a.merge:
        model = model.merge_and_unload()
    model.eval()

    prompt = build_prompt({"instruction": a.instruction, "input": a.input})
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=a.max_new_tokens, do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
    print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip())


if __name__ == "__main__":
    main()
