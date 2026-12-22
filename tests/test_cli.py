"""The command line entry points, run exactly as a user would run them."""

import os
import subprocess
import sys

import pytest

ENV = {**os.environ, "PYTHONPATH": "src"}


def run(*args):
    return subprocess.run(
        [sys.executable, "-m", *args], capture_output=True, text=True, env=ENV, check=False
    )


def test_data_cli_ok():
    r = run("finetune.data", "data/support_sample.jsonl", "--test", "data/support_test.jsonl")
    assert r.returncode == 0, r.stderr
    assert "no overlap" in r.stdout


def test_data_cli_missing_file():
    r = run("finetune.data", "does/not/exist.jsonl")
    assert r.returncode == 1
    assert "INVALID" in r.stderr


def test_data_cli_requires_argument():
    assert run("finetune.data").returncode == 2


@pytest.mark.parametrize("module", ["finetune.train", "finetune.infer", "finetune.evaluate"])
def test_help_works_without_gpu_libraries(module):
    r = run(module, "--help")
    assert r.returncode == 0
    assert "usage" in r.stdout.lower()


def test_train_rejects_bad_config(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("model_name: m\ndataset_path: d\noutput_dir: o\nlora:\n  r: 0\n", "utf-8")
    r = run("finetune.train", "--config", str(bad))
    assert r.returncode != 0
    assert "lora.r" in r.stderr


def test_dpo_requires_base_adapter(tmp_path):
    cfg = tmp_path / "dpo.yaml"
    cfg.write_text(
        "preset: smollm2-135m\ndataset_path: data/support_preferences.jsonl\noutput_dir: o\n",
        "utf-8",
    )
    r = run("finetune.train_dpo", "--config", str(cfg))
    assert r.returncode != 0 and "base_adapter is required" in r.stderr


def test_dpo_rejects_missing_sft_adapter(tmp_path):
    cfg = tmp_path / "dpo.yaml"
    cfg.write_text(
        "preset: smollm2-135m\nbase_adapter: nope/\ndataset_path: d\noutput_dir: o\n", "utf-8"
    )
    r = run("finetune.train_dpo", "--config", str(cfg))
    assert r.returncode != 0 and "Run SFT first" in r.stderr


def test_evaluate_rejects_a_batch_without_questions():
    r = run("finetune.evaluate", *"--base b --adapter a --data d.jsonl --batch-size -1".split())
    assert r.returncode == 2
    assert "--batch-size must be at least 1" in r.stderr


def test_benchmark_rejects_an_adapter_that_sits_on_another_one(tmp_path):
    (tmp_path / "stack.json").write_text('{"base_adapter": "outputs/sft"}', encoding="utf-8")
    r = run("finetune.benchmark", "--base", "b", "--adapter", str(tmp_path))
    assert r.returncode == 1
    assert "outputs/sft" in r.stderr
