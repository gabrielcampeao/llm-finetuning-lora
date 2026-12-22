"""End-to-end test: train -> save -> infer -> evaluate, with a tiny random model.

Skipped automatically when torch/transformers are not installed (the fast CI job).
Run locally with:  pytest -m integration
"""

import json
import shutil
import sys

import pytest

pytest.importorskip("torch")
pytest.importorskip("trl")

from finetune.models import PRESETS  # noqa: E402

pytestmark = pytest.mark.integration

TINY_MODEL = "hf-internal-testing/tiny-random-LlamaForCausalLM"


@pytest.fixture(scope="module")
def trained_adapter(tmp_path_factory):
    out = tmp_path_factory.mktemp("adapter")
    cfg = tmp_path_factory.mktemp("cfg") / "c.yaml"
    cfg.write_text(
        f"model_name: {TINY_MODEL}\n"
        "dataset_path: data/support_sample.jsonl\n"
        f"output_dir: {out.as_posix()}\n"
        "use_4bit: false\nmax_seq_length: 128\nval_split: 0.1\n"
        "lora:\n  r: 4\n  alpha: 8\n  target_modules: [q_proj, v_proj]\n"
        "training:\n  epochs: 1\n  batch_size: 4\n  gradient_accumulation_steps: 1\n"
        "  learning_rate: 1e-3\n  logging_steps: 1\n",
        encoding="utf-8",
    )
    from finetune import train

    old = sys.argv
    sys.argv = ["train", "--config", str(cfg)]
    try:
        train.main()
    finally:
        sys.argv = old
    return out


def test_adapter_files_are_saved(trained_adapter):
    assert (trained_adapter / "adapter_config.json").exists()
    assert (trained_adapter / "adapter_model.safetensors").exists()


def test_loss_history_is_logged(trained_adapter):
    history = json.loads((trained_adapter / "log_history.json").read_text(encoding="utf-8"))
    losses = [h["loss"] for h in history if "loss" in h]
    assert losses and all(loss == loss for loss in losses)  # present and not NaN
    assert any("eval_loss" in h for h in history)  # validation split was used


def test_adapter_config_matches_yaml(trained_adapter):
    conf = json.loads((trained_adapter / "adapter_config.json").read_text(encoding="utf-8"))
    assert conf["r"] == 4
    assert conf["lora_alpha"] == 8
    assert set(conf["target_modules"]) == {"q_proj", "v_proj"}


@pytest.mark.parametrize("merge", [False, True])
def test_inference_returns_text(trained_adapter, merge):
    from finetune.infer import generate, load_model

    tok, model = load_model(TINY_MODEL, str(trained_adapter), merge=merge)
    out = generate(tok, model, {"instruction": "Classify.", "input": "Great!"}, max_new_tokens=5)
    assert isinstance(out, str)
    assert "###" not in out  # stop cleanup applied


def test_lora_layers_are_loaded(trained_adapter):
    from finetune.infer import load_model

    _, model = load_model(TINY_MODEL, str(trained_adapter))
    names = [n for n, _ in model.named_parameters()]
    assert any("lora_A" in n for n in names) and any("lora_B" in n for n in names)


def test_evaluate_cli_prints_both_models(trained_adapter, capsys, monkeypatch):
    from finetune import evaluate

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate",
            "--base",
            TINY_MODEL,
            "--adapter",
            str(trained_adapter),
            "--data",
            "data/support_test.jsonl",
            "--max-new-tokens",
            "4",
        ],
    )
    evaluate.main()
    out = capsys.readouterr().out
    assert "base" in out and "fine-tuned" in out


def test_batched_answers_match_one_at_a_time(trained_adapter):
    from finetune.data import load_jsonl
    from finetune.infer import generate, generate_batch, load_model

    tok, model = load_model(TINY_MODEL, str(trained_adapter))
    records = load_jsonl("data/support_test.jsonl")
    single = [generate(tok, model, r, 6) for r in records]
    assert generate_batch(tok, model, records, 6) == single


def test_evaluate_compares_several_adapters(trained_adapter, tmp_path, monkeypatch, capsys):
    from finetune import evaluate

    save = tmp_path / "scores.json"
    adapter = str(trained_adapter)
    args = ["--base", TINY_MODEL, "--adapter", adapter, "--adapter", adapter + "/"]
    args += ["--data", "data/support_test.jsonl", "--max-new-tokens", "4", "--batch-size", "4"]
    monkeypatch.setattr(sys, "argv", ["evaluate", *args, "--save", str(save)])
    with pytest.raises(SystemExit, match="same name"):
        evaluate.main()
    copy = tmp_path / "copy"
    shutil.copytree(trained_adapter, copy)
    args[5] = str(copy)
    monkeypatch.setattr(sys, "argv", ["evaluate", *args, "--save", str(save)])
    evaluate.main()
    results = json.loads(save.read_text(encoding="utf-8"))
    assert list(results) == ["base", trained_adapter.name, "copy"]
    assert results["copy"]["n"] == 6
    assert len(results["copy"]["predictions"]) == 6
    assert "p_vs_base" not in results["base"]
    assert 0 <= results["copy"]["p_vs_base"] <= 1
    assert results["copy"]["predictions"] == results[trained_adapter.name]["predictions"]
    assert f"copy against {trained_adapter.name}: +0.000, p = 1.0000" in capsys.readouterr().out


def _train(tmp_path_factory, dataset, extra=""):
    out = tmp_path_factory.mktemp("adapter")
    cfg = tmp_path_factory.mktemp("cfg") / "c.yaml"
    cfg.write_text(
        f"model_name: {TINY_MODEL}\ndataset_path: {dataset}\noutput_dir: {out.as_posix()}\n"
        "use_4bit: false\nmax_seq_length: 128\nval_split: 0.2\n"
        "lora:\n  r: 4\n  alpha: 8\n  target_modules: [q_proj, v_proj]\n"
        "training:\n  epochs: 30\n  batch_size: 8\n  gradient_accumulation_steps: 1\n"
        f"  learning_rate: 1e-3\n  logging_steps: 1\n{extra}",
        encoding="utf-8",
    )
    from finetune import train

    old = sys.argv
    sys.argv = ["train", "--config", str(cfg)]
    try:
        train.main()
    finally:
        sys.argv = old
    return out


def test_training_on_chat_format(tmp_path_factory):
    out = _train(tmp_path_factory, "data/support_chat_sample.jsonl")
    assert (out / "adapter_model.safetensors").exists()


def test_early_stopping_ends_before_max_epochs(tmp_path_factory):
    # A random tiny model plateaus at once (eval loss drops ~0.0001 per epoch). With the
    # default 0.01 threshold that counts as no improvement, so 30 epochs get cut short.
    out = _train(tmp_path_factory, "data/support_sample.jsonl", "  early_stopping_patience: 1\n")
    history = json.loads((out / "log_history.json").read_text(encoding="utf-8"))
    last_epoch = max(h["epoch"] for h in history if "epoch" in h)
    assert last_epoch < 30


OPEN_PRESETS = sorted(n for n, p in PRESETS.items() if not p.gated)


@pytest.mark.parametrize("preset", OPEN_PRESETS)
def test_preset_targets_exist_in_real_architecture(preset):
    """Build each model from its Hub config on the meta device (no weights downloaded)
    and check every preset target matches a real layer."""
    import torch
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM

    from finetune.models import get_preset, missing_target_modules

    p = get_preset(preset)
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(p.hub_id))
    names = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]
    assert missing_target_modules(names, p.target_modules) == []


def test_benchmark_runs_end_to_end(trained_adapter):
    pytest.importorskip("lm_eval")
    from finetune.benchmark import compare, run_harness

    args = f"pretrained={TINY_MODEL},dtype=float32"
    base = run_harness(args, ["arc_easy"], limit=4, batch_size=4)
    tuned = run_harness(f"{args},peft={trained_adapter}", ["arc_easy"], limit=4, batch_size=4)
    (row,) = compare(base, tuned)
    assert 0.0 <= row.base <= 1.0 and 0.0 <= row.tuned <= 1.0


@pytest.fixture(scope="module")
def dpo_adapter(trained_adapter, tmp_path_factory):
    out = tmp_path_factory.mktemp("dpo")
    cfg = tmp_path_factory.mktemp("cfgdpo") / "dpo.yaml"
    cfg.write_text(
        f"model_name: {TINY_MODEL}\nbase_adapter: {trained_adapter.as_posix()}\n"
        f"dataset_path: data/support_preferences.jsonl\noutput_dir: {out.as_posix()}\n"
        "max_seq_length: 128\nval_split: 0.0\ndpo:\n  beta: 0.1\n"
        "lora:\n  r: 4\n  alpha: 8\n  target_modules: [q_proj, v_proj]\n"
        "training:\n  epochs: 1\n  batch_size: 8\n  gradient_accumulation_steps: 1\n"
        "  learning_rate: 1e-4\n  logging_steps: 1\n",
        encoding="utf-8",
    )
    from finetune import train_dpo

    old = sys.argv
    sys.argv = ["train_dpo", "--config", str(cfg)]
    try:
        train_dpo.main()
    finally:
        sys.argv = old
    return out


def test_dpo_saves_adapter_and_stack(dpo_adapter, trained_adapter):
    from finetune.infer import base_adapter_of

    assert (dpo_adapter / "adapter_model.safetensors").exists()
    assert base_adapter_of(str(dpo_adapter)) == str(trained_adapter.resolve())
    history = json.loads((dpo_adapter / "log_history.json").read_text(encoding="utf-8"))
    assert any("rewards/accuracies" in h for h in history)  # DPO metrics were logged


def test_stacked_adapter_generates(dpo_adapter):
    from finetune.infer import generate, load_model

    tok, model = load_model(TINY_MODEL, str(dpo_adapter))
    assert isinstance(generate(tok, model, {"instruction": "Hi", "input": ""}, 4), str)


def test_pref_eval_cli_end_to_end(trained_adapter, dpo_adapter, capsys, monkeypatch):
    from finetune import pref_eval

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pref_eval",
            "--base",
            TINY_MODEL,
            "--adapter",
            str(trained_adapter),
            "--adapter",
            str(dpo_adapter),
            "--data",
            "data/support_preferences_test.jsonl",
        ],
    )
    pref_eval.main()
    out = capsys.readouterr().out
    assert "implicit reward" in out and "base" in out


def train_with(tmp_path, body):
    from finetune import train

    tmp_path.mkdir(exist_ok=True)
    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        f"model_name: {TINY_MODEL}\ndataset_path: data/support_sample.jsonl\n"
        f"output_dir: {(tmp_path / 'out').as_posix()}\nmax_seq_length: 128\nval_split: 0.0\n"
        f"training:\n  epochs: 1\n  batch_size: 8\n  gradient_accumulation_steps: 1\n{body}",
        encoding="utf-8",
    )
    old = sys.argv
    sys.argv = ["train", "--config", str(cfg)]
    try:
        train.main()
    finally:
        sys.argv = old
    return tmp_path / "out"


def test_lora_variants_reach_the_adapter(tmp_path):
    out = train_with(tmp_path, "lora:\n  r: 4\n  use_rslora: true\n  use_dora: true\n")
    conf = json.loads((out / "adapter_config.json").read_text(encoding="utf-8"))
    assert (conf["use_rslora"], conf["use_dora"]) == (True, True)


def test_batches_can_be_grouped_by_length(tmp_path):
    import torch

    out = train_with(tmp_path, "  group_by_length: true\n")
    args = torch.load(out / "training_args.bin", weights_only=False)
    assert args.train_sampling_strategy == "group_by_length"


def test_each_epoch_is_saved_unless_that_is_switched_off(tmp_path):
    kept = train_with(tmp_path / "kept", "")
    assert list(kept.glob("checkpoint-*"))
    skipped = train_with(tmp_path / "skipped", "  save_each_epoch: false\n")
    assert not list(skipped.glob("checkpoint-*"))


def test_full_training_saves_a_model_that_evaluation_can_load(tmp_path):
    from finetune.infer import generate, load_model

    out = train_with(tmp_path, "method: full\n")
    assert not (out / "adapter_config.json").exists()
    tok, model = load_model(TINY_MODEL, str(out))
    assert isinstance(generate(tok, model, {"instruction": "Hi", "input": ""}, 3), str)
    _, base = load_model(TINY_MODEL, None)
    name = "model.layers.0.mlp.up_proj.weight"
    assert not (model.state_dict()[name].cpu() == base.state_dict()[name].cpu()).all()


def test_full_training_refuses_a_folder_that_holds_an_adapter(tmp_path):
    """Evaluation would load the old adapter from there instead of the new model."""
    train_with(tmp_path, "lora:\n  r: 4\n")
    with pytest.raises(SystemExit, match="already holds a LoRA adapter"):
        train_with(tmp_path, "method: full\n")
