"""Preference tuning with DPO, stacked on top of an SFT adapter.

Usage:
    python -m finetune.train_dpo --config configs/smollm-dpo.yaml

The pipeline mirrors what OpenAI recommends for its API (SFT first, then DPO):

1. Load the base model and **merge the SFT adapter** into it (``base_adapter``).
   The merged model is the starting point *and* the reference model.
2. Train a **new LoRA adapter** with DPO on (prompt, chosen, rejected) triples.
   With LoRA, TRL uses "base with the adapter switched off" as the reference, which
   here is exactly the SFT model. No second copy of the weights is needed.
3. Save the DPO adapter plus ``stack.json`` naming the SFT adapter underneath, so
   ``finetune.infer`` and ``finetune.evaluate`` rebuild the full stack.

DPO in one sentence: raise the probability of the chosen answer relative to the
rejected one, measured against the reference model, with ``beta`` limiting how far
the model may drift from it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from finetune.config import load_config
from finetune.preferences import load_preferences, to_dpo_row
from finetune.train import MIN_RECORDS_FOR_EVAL, choose_precision, warmup_steps

STACK_FILE = "stack.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="DPO preference tuning on top of SFT")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if not cfg.base_adapter:
        raise SystemExit("base_adapter is required: DPO starts from an SFT adapter.")
    if not Path(cfg.base_adapter, "adapter_config.json").exists():
        raise SystemExit(f"No adapter found at base_adapter={cfg.base_adapter!r}. Run SFT first.")

    records = load_preferences(cfg.dataset_path)  # validate before loading any model

    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from trl import DPOConfig, DPOTrainer

    set_seed(cfg.seed)
    has_cuda = torch.cuda.is_available()
    precision = choose_precision(has_cuda, has_cuda and torch.cuda.is_bf16_supported())
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_adapter)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name, dtype=dtype, device_map="auto" if has_cuda else None
    )
    model = PeftModel.from_pretrained(model, cfg.base_adapter).merge_and_unload()

    ds = Dataset.from_list([to_dpo_row(r) for r in records])
    eval_ds = None
    if cfg.val_split > 0 and len(ds) >= MIN_RECORDS_FOR_EVAL:
        split = ds.train_test_split(test_size=cfg.val_split, seed=cfg.seed)
        ds, eval_ds = split["train"], split["test"]

    t = cfg.training
    dpo_args = DPOConfig(
        output_dir=cfg.output_dir,
        beta=cfg.dpo.beta,
        num_train_epochs=t.epochs,
        per_device_train_batch_size=t.batch_size,
        gradient_accumulation_steps=t.gradient_accumulation_steps,
        learning_rate=t.learning_rate,
        warmup_steps=warmup_steps(len(ds), t),
        logging_steps=t.logging_steps,
        lr_scheduler_type="cosine",
        eval_strategy="epoch" if eval_ds is not None else "no",
        save_strategy="no",
        bf16=precision == "bf16",
        fp16=precision == "fp16",
        max_length=cfg.max_seq_length,
        report_to="none",
        seed=cfg.seed,
    )
    targets = cfg.lora.target_modules or ["q_proj", "v_proj"]
    trainer = DPOTrainer(
        model=model,
        ref_model=None,  # with peft_config, the reference is the model without the new adapter
        args=dpo_args,
        train_dataset=ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        peft_config=LoraConfig(
            r=cfg.lora.r,
            lora_alpha=cfg.lora.alpha,
            lora_dropout=cfg.lora.dropout,
            target_modules=targets,
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    trainer.train()
    out = Path(cfg.output_dir)
    trainer.save_model(str(out))
    tokenizer.save_pretrained(str(out))
    (out / STACK_FILE).write_text(
        json.dumps({"base_adapter": str(Path(cfg.base_adapter).resolve())}, indent=2),
        encoding="utf-8",
    )
    (out / "log_history.json").write_text(
        json.dumps(trainer.state.log_history, indent=2), encoding="utf-8"
    )
    print(f"DPO adapter saved to {out} (stacked on {cfg.base_adapter})")


if __name__ == "__main__":
    main()
