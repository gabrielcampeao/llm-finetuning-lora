"""Supervised fine-tuning (SFT) with LoRA/QLoRA, or on every weight with `method: full`.

Usage:
    python -m finetune.train --config configs/tinyllama-lora.yaml
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from finetune.config import Config, TrainingSettings, load_config
from finetune.data import build_prompt, load_jsonl, to_prompt_completion
from finetune.models import missing_target_modules

MIN_RECORDS_FOR_EVAL = 10  # below this, a validation split is too noisy to be useful


def choose_precision(has_cuda: bool, bf16_supported: bool) -> str:
    """Pick the training precision the hardware actually supports.

    bf16 needs an Ampere or newer GPU (A100, RTX 30xx/40xx). Older GPUs such as the
    free Colab T4 only do fp16, and the CPU trains in fp32.
    """
    if not has_cuda:
        return "fp32"
    return "bf16" if bf16_supported else "fp16"


def detect_precision() -> str:
    """The training precision for this machine.

    Without including_emulation=False torch also says yes to GPUs that only imitate bf16.
    On a GTX 1050 Ti that made each training step 41 % slower than fp16.
    """
    import torch

    has_cuda = torch.cuda.is_available()
    return choose_precision(
        has_cuda, has_cuda and torch.cuda.is_bf16_supported(including_emulation=False)
    )


def count_too_long(records: list[dict], tokenizer, max_len: int) -> int:
    """How many examples (prompt + answer + EOS) do not fit in max_len tokens.

    TRL silently truncates long examples, and drops any whose answer is cut away
    entirely, so without this check data can vanish without a trace.
    """
    total = 0
    for r in records:
        n = len(tokenizer(build_prompt(r) + r["output"])["input_ids"]) + 1  # + EOS
        total += n > max_len
    return total


def warmup_steps(n_train: int, t: TrainingSettings) -> int:
    """Convert warmup_ratio into an integer step count.

    Done here (not by the library) because `warmup_ratio` was removed from recent
    transformers releases; computing it ourselves works on every version.
    """
    per_step = t.batch_size * t.gradient_accumulation_steps
    total = math.ceil(n_train / per_step) * t.epochs
    return math.ceil(total * t.warmup_ratio)


def peft_settings(cfg: Config):
    """Translate the lora section into PEFT's own config class."""
    from peft import LoraConfig

    return LoraConfig(
        r=cfg.lora.r,
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        target_modules=cfg.lora.target_modules,
        use_rslora=cfg.lora.use_rslora,
        use_dora=cfg.lora.use_dora,
        bias="none",
        task_type="CAUSAL_LM",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA/QLoRA fine-tuning")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)

    # Validate data BEFORE downloading gigabytes of model weights.
    records = load_jsonl(cfg.dataset_path)

    full = cfg.method == "full"
    if full and Path(cfg.output_dir, "adapter_config.json").exists():
        raise SystemExit(
            f"{cfg.output_dir} already holds a LoRA adapter, and evaluation would load that "
            "instead of the new model. Choose another output_dir."
        )

    # Heavy imports live here so config/data stay testable without a GPU.
    import torch
    from datasets import Dataset
    from peft import prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        EarlyStoppingCallback,
        TrainerCallback,
        set_seed,
    )
    from trl import SFTConfig, SFTTrainer

    set_seed(cfg.seed)
    has_cuda = torch.cuda.is_available()
    precision = detect_precision()
    compute_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[
        precision
    ]
    print(f"Precision: {precision}")
    if cfg.use_4bit and not has_cuda:
        raise SystemExit("use_4bit=true requires a CUDA GPU. Set use_4bit: false to run on CPU.")

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    too_long = count_too_long(records, tokenizer, cfg.max_seq_length)
    if too_long:
        print(
            f"WARNING: {too_long}/{len(records)} examples exceed max_seq_length="
            f"{cfg.max_seq_length} tokens and will be truncated or dropped. "
            "Raise max_seq_length or shorten them."
        )

    quant = None
    if cfg.use_4bit:
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",  # NF4 matches the normal distribution of weights
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,  # also quantizes the quantization constants
        )
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        quantization_config=quant,
        # Trained weights stay in fp32: a small update rounds to zero in half precision.
        # PEFT already does this for the LoRA layers.
        dtype=torch.float32 if full else compute_dtype,
        device_map="auto" if has_cuda else None,
    )
    if cfg.use_4bit:
        model = prepare_model_for_kbit_training(model)

    # Fail fast with the real layer names instead of a deep PEFT error, or worse,
    # a run that silently trains fewer layers than intended.
    module_names = [n for n, _ in model.named_modules()]
    targets = cfg.lora.target_modules or ["q_proj", "v_proj"]  # set by resolve_preset()
    missing = [] if full else missing_target_modules(module_names, targets)
    if missing:
        available = sorted({n.rsplit(".", 1)[-1] for n in module_names if "proj" in n})
        raise SystemExit(
            f"lora.target_modules {missing} not found in {cfg.model_name}. "
            f"Layers available: {available}. Tip: use a preset (python -m finetune.models)."
        )

    # Prompt/completion format: TRL masks the prompt so the loss only counts answer tokens,
    # and appends EOS to each completion so the model learns where to stop.
    ds = Dataset.from_list([to_prompt_completion(r) for r in records])
    eval_ds = None
    if cfg.val_split > 0 and len(ds) >= MIN_RECORDS_FOR_EVAL:
        split = ds.train_test_split(test_size=cfg.val_split, seed=cfg.seed)
        ds, eval_ds = split["train"], split["test"]

    t = cfg.training
    # Early stopping (offered by hosted services too) needs a validation set and keeps
    # the checkpoint with the lowest validation loss instead of the last one. The
    # threshold matters: without it a plateau that still drops by 0.0001 per epoch
    # counts as "improving" forever and training never stops.
    early_stop = eval_ds is not None and t.early_stopping_patience > 0
    sft_args = SFTConfig(
        output_dir=cfg.output_dir,
        num_train_epochs=t.epochs,
        per_device_train_batch_size=t.batch_size,
        gradient_accumulation_steps=t.gradient_accumulation_steps,
        learning_rate=t.learning_rate,
        warmup_steps=warmup_steps(len(ds), t),
        logging_steps=t.logging_steps,
        lr_scheduler_type="cosine",
        eval_strategy="epoch" if eval_ds is not None else "no",
        save_strategy="epoch" if early_stop else "no",  # only early stopping reads them back
        bf16=precision == "bf16",
        fp16=precision == "fp16",
        max_length=cfg.max_seq_length,
        train_sampling_strategy="group_by_length" if t.group_by_length else "random",
        completion_only_loss=True,
        report_to="none",
        seed=cfg.seed,
        load_best_model_at_end=early_stop,
        metric_for_best_model="eval_loss" if early_stop else None,
        greater_is_better=False if early_stop else None,
    )
    callbacks: list[TrainerCallback] = (
        [EarlyStoppingCallback(t.early_stopping_patience, t.early_stopping_threshold)]
        if early_stop
        else []
    )
    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=ds,
        eval_dataset=eval_ds,
        peft_config=None if full else peft_settings(cfg),
        processing_class=tokenizer,
        callbacks=callbacks,
    )
    if not full:
        trainer.model.print_trainable_parameters()  # type: ignore[union-attr,operator]
    trainer.train()
    trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)
    # Keep the loss history next to the adapter so it can be plotted later.
    history = Path(cfg.output_dir) / "log_history.json"
    history.write_text(json.dumps(trainer.state.log_history, indent=2), encoding="utf-8")
    print(f"{'Model' if full else 'LoRA adapter'} saved to {cfg.output_dir}")


if __name__ == "__main__":
    main()
