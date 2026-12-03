"""Load and validate the training configuration (YAML -> typed dataclasses).

Why dataclasses + YAML: experiments are described in version-controlled files
instead of long CLI flags, and typos fail fast with a clear error instead of
silently falling back to defaults.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class LoraSettings:
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: ["q_proj", "v_proj"])


@dataclass
class TrainingSettings:
    epochs: int = 3
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.03
    logging_steps: int = 10
    early_stopping_patience: int = 0  # 0 = off; else stop after N epochs without improvement
    early_stopping_threshold: float = 0.01  # smaller drops in eval loss count as no improvement


@dataclass
class Config:
    model_name: str
    dataset_path: str
    output_dir: str
    use_4bit: bool = False
    max_seq_length: int = 512
    val_split: float = 0.1
    seed: int = 42
    lora: LoraSettings = field(default_factory=LoraSettings)
    training: TrainingSettings = field(default_factory=TrainingSettings)

    def validate(self) -> None:
        if not 0.0 <= self.val_split < 1.0:
            raise ValueError("val_split must be in [0, 1).")
        if self.lora.r <= 0 or self.lora.alpha <= 0:
            raise ValueError("lora.r and lora.alpha must be positive.")
        if not 0.0 <= self.lora.dropout < 1.0:
            raise ValueError("lora.dropout must be in [0, 1).")
        if self.max_seq_length < 16:
            raise ValueError("max_seq_length is too small (< 16).")
        if self.training.learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if self.training.early_stopping_threshold < 0:
            raise ValueError("early_stopping_threshold must not be negative.")
        if self.training.early_stopping_patience < 0:
            raise ValueError("early_stopping_patience must be 0 (off) or positive.")
        if self.training.batch_size <= 0 or self.training.epochs <= 0:
            raise ValueError("batch_size and epochs must be positive.")


def _coerce(obj: Any, prefix: str) -> None:
    """Convert numeric fields to their declared type, in place.

    YAML 1.1 (used by PyYAML) reads `2e-4` without a dot as the *string* "2e-4",
    which would crash later with a confusing TypeError. Here it becomes 0.0002,
    and a value that really is not a number gets an error naming the field.
    """
    for f in fields(obj):
        value = getattr(obj, f.name)
        kind = {"int": int, "float": float, "bool": bool}.get(str(f.type))
        if (
            kind is None
            or isinstance(value, kind)
            and not (kind is int and isinstance(value, bool))
        ):
            continue
        try:
            if kind is bool:
                raise ValueError
            setattr(obj, f.name, kind(float(value)) if kind is int else kind(value))
        except (TypeError, ValueError):
            raise ValueError(f"{prefix}{f.name} must be {kind.__name__}, got {value!r}.") from None


def load_config(path: str | Path) -> Config:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8-sig")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid config {path}: top level must be a mapping (key: value).")
    try:
        lora = LoraSettings(**(raw.pop("lora", None) or {}))
        training = TrainingSettings(**(raw.pop("training", None) or {}))
        cfg = Config(**raw, lora=lora, training=training)
    except TypeError as exc:  # unknown or missing keys
        raise ValueError(f"Invalid config {path}: {exc}") from exc
    _coerce(cfg, "")
    _coerce(cfg.lora, "lora.")
    _coerce(cfg.training, "training.")
    cfg.validate()
    return cfg
