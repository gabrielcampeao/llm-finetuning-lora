"""Supervised fine-tuning (SFT) with LoRA/QLoRA.

Usage:
    python -m finetune.train --config configs/tinyllama-lora.yaml
"""

from __future__ import annotations

import argparse

from finetune.config import load_config
from finetune.data import format_example, load_jsonl

MIN_RECORDS_FOR_EVAL = 10  # below this, a validation split is too noisy to be useful


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA/QLoRA fine-tuning")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)

    # Validate data BEFORE downloading gigabytes of model weights.
    records = load_jsonl(cfg.dataset_path)

    # Heavy imports live here so config/data stay testable without a GPU.
    import torch
    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
    from trl import SFTConfig, SFTTrainer

    set_seed(cfg.seed)
    has_cuda = torch.cuda.is_available()
    if cfg.use_4bit and not has_cuda:
        raise SystemExit("use_4bit=true requires a CUDA GPU. Set use_4bit: false to run on CPU.")

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant = None
    if cfg.use_4bit:
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",  # NF4 matches the normal distribution of weights
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,  # also quantizes the quantization constants
        )
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        quantization_config=quant,
        torch_dtype=torch.bfloat16 if has_cuda else torch.float32,
        device_map="auto" if has_cuda else None,
    )
    if cfg.use_4bit:
        model = prepare_model_for_kbit_training(model)

    ds = Dataset.from_list([{"text": format_example(r, tokenizer.eos_token)} for r in records])
    eval_ds = None
    if cfg.val_split > 0 and len(ds) >= MIN_RECORDS_FOR_EVAL:
        split = ds.train_test_split(test_size=cfg.val_split, seed=cfg.seed)
        ds, eval_ds = split["train"], split["test"]

    lora = LoraConfig(
        r=cfg.lora.r,
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        target_modules=cfg.lora.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    t = cfg.training
    sft_args = SFTConfig(
        output_dir=cfg.output_dir,
        num_train_epochs=t.epochs,
        per_device_train_batch_size=t.batch_size,
        gradient_accumulation_steps=t.gradient_accumulation_steps,
        learning_rate=t.learning_rate,
        warmup_ratio=t.warmup_ratio,
        logging_steps=t.logging_steps,
        lr_scheduler_type="cosine",
        eval_strategy="epoch" if eval_ds is not None else "no",
        save_strategy="epoch",
        bf16=has_cuda,
        max_seq_length=cfg.max_seq_length,
        dataset_text_field="text",
        report_to="none",
        seed=cfg.seed,
    )
    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=ds,
        eval_dataset=eval_ds,
        peft_config=lora,
        processing_class=tokenizer,
    )
    trainer.model.print_trainable_parameters()
    trainer.train()
    trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)
    print(f"LoRA adapter saved to {cfg.output_dir}")


if __name__ == "__main__":
    main()
