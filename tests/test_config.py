from pathlib import Path

import pytest

from finetune.config import load_config

BASE = "model_name: m\ndataset_path: d\noutput_dir: o\n"


def _cfg(tmp_path, extra):
    p = tmp_path / "c.yaml"
    p.write_text(BASE + extra, encoding="utf-8")
    return p


def test_example_config_loads():
    cfg = load_config("configs/tinyllama-lora.yaml")
    assert cfg.lora.r == 16
    assert cfg.training.learning_rate == pytest.approx(2e-4)


def test_invalid_val_split(tmp_path):
    with pytest.raises(ValueError, match="val_split"):
        load_config(_cfg(tmp_path, "val_split: 1.5\n"))


def test_unknown_key_fails_fast(tmp_path):
    with pytest.raises(ValueError, match="Invalid config"):
        load_config(_cfg(tmp_path, "learning_rat: 0.1\n"))


def test_negative_early_stopping_rejected(tmp_path):
    with pytest.raises(ValueError, match="early_stopping_patience"):
        load_config(_cfg(tmp_path, "training:\n  early_stopping_patience: -1\n"))


SHIPPED_CONFIGS = sorted(str(p) for p in Path("configs").glob("*.yaml"))


@pytest.mark.parametrize("path", SHIPPED_CONFIGS)
def test_every_shipped_config_is_valid(path):
    load_config(path)


def test_negative_early_stopping_threshold_rejected(tmp_path):
    with pytest.raises(ValueError, match="early_stopping_threshold"):
        load_config(_cfg(tmp_path, "training:\n  early_stopping_threshold: -0.1\n"))


def test_dpo_settings_load_and_validate(tmp_path):
    cfg = load_config(_cfg(tmp_path, "base_adapter: outputs/x\ndpo:\n  beta: 5e-2\n"))
    assert cfg.dpo.beta == pytest.approx(0.05)  # YAML "5e-2" coerced from text
    assert cfg.base_adapter == "outputs/x"
    with pytest.raises(ValueError, match="dpo.beta"):
        load_config(_cfg(tmp_path, "dpo:\n  beta: 0\n"))
