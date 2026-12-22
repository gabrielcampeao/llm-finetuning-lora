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


def _write(tmp_path, lora="", extra=""):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        f"model_name: m\ndataset_path: d\noutput_dir: o\n{extra}lora:\n  r: 8\n{lora}",
        encoding="utf-8",
    )
    return cfg


def test_lora_variants_are_off_by_default(tmp_path):
    cfg = load_config(_write(tmp_path))
    assert (cfg.lora.use_rslora, cfg.lora.use_dora) == (False, False)
    assert cfg.method == "lora"


def test_lora_variants_can_be_turned_on(tmp_path):
    cfg = load_config(_write(tmp_path, "  use_rslora: true\n  use_dora: true\n"))
    assert (cfg.lora.use_rslora, cfg.lora.use_dora) == (True, True)


def test_unknown_method_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="method must be lora or full"):
        load_config(_write(tmp_path, extra="method: prefix\n"))


def test_full_training_in_4_bits_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="use_4bit"):
        load_config(_write(tmp_path, extra="method: full\nuse_4bit: true\n"))
