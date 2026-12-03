import pytest

from finetune.config import load_config


def test_config_exemplo_carrega():
    cfg = load_config("configs/tinyllama-lora.yaml")
    assert cfg.lora.r == 16
    assert cfg.training.learning_rate == pytest.approx(2e-4)


def test_val_split_invalido(tmp_path):
    p = tmp_path / "c.yaml"
    yaml_txt = "model_name: m\ndataset_path: d\noutput_dir: o\nval_split: 1.5\n"
    p.write_text(yaml_txt, encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(p)
