"""Model presets and the target module check."""

import pytest

from finetune.config import load_config
from finetune.models import PRESETS, get_preset, missing_target_modules

QWEN35_NAMES = [
    "model.layers.0.linear_attn.in_proj_qkv",
    "model.layers.0.linear_attn.out_proj",
    "model.layers.3.self_attn.q_proj",
    "model.layers.3.self_attn.v_proj",
]
GEMMA4_NAMES = [
    "model.language_model.layers.0.self_attn.q_proj",
    "model.vision_tower.encoder.layers.0.attn.qkv",
]


def test_every_preset_is_well_formed():
    for name, p in PRESETS.items():
        assert p.name == name
        assert "/" in p.hub_id
        assert p.target_modules
        assert p.params_b > 0


def test_unknown_preset_lists_known_ones():
    with pytest.raises(ValueError, match="qwen3.5-0.8b"):
        get_preset("gpt-5")


def test_classic_targets_detect_phi_fused_layers():
    names = ["model.layers.0.self_attn.qkv_proj", "model.layers.0.mlp.gate_up_proj"]
    assert missing_target_modules(names, ["q_proj", "k_proj", "v_proj"]) == [
        "q_proj",
        "k_proj",
        "v_proj",
    ]
    assert missing_target_modules(names, get_preset("phi4-mini").target_modules) == [
        "o_proj",
        "down_proj",
    ]  # these two exist in the real model, just not in this short list


def test_qwen35_preset_covers_both_attention_types():
    targets = get_preset("qwen3.5-0.8b").target_modules
    assert "in_proj_qkv" in targets and "q_proj" in targets
    assert missing_target_modules(QWEN35_NAMES, ["in_proj_qkv", "q_proj", "v_proj"]) == []


def test_gemma4_regex_matches_language_model_only():
    regex = get_preset("gemma4-e2b").target_modules
    assert missing_target_modules(GEMMA4_NAMES, regex) == []
    assert missing_target_modules(GEMMA4_NAMES[1:], regex) == [regex]  # vision layer alone


def test_all_linear_always_matches():
    assert missing_target_modules(["anything"], "all-linear") == []


def test_preset_fills_model_and_targets(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("preset: phi4-mini\ndataset_path: d\noutput_dir: o\n", encoding="utf-8")
    cfg = load_config(p)
    assert cfg.model_name == "microsoft/Phi-4-mini-instruct"
    assert "qkv_proj" in cfg.lora.target_modules


def test_explicit_values_override_preset(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(
        "preset: qwen3-0.6b\nmodel_name: my/fork\ndataset_path: d\noutput_dir: o\n"
        "lora:\n  target_modules: [q_proj]\n",
        encoding="utf-8",
    )
    cfg = load_config(p)
    assert cfg.model_name == "my/fork"
    assert cfg.lora.target_modules == ["q_proj"]


def test_model_or_preset_required(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("dataset_path: d\noutput_dir: o\n", encoding="utf-8")
    with pytest.raises(ValueError, match="model_name or preset"):
        load_config(p)


def test_models_cli_lists_presets(capsys):
    from finetune.models import main

    main()
    out = capsys.readouterr().out
    assert "qwen3.5-0.8b" in out and "gated" in out
