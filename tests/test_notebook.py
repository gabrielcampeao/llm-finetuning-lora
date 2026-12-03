"""The Colab notebook can't be run in CI (it needs a GPU), so check what we can:
it is valid, and every config it writes passes the real config validation."""

import json
import re

import pytest

from finetune.config import load_config

NB = json.loads(open("notebooks/qlora_colab.ipynb", encoding="utf-8").read())
SOURCES = ["".join(c["source"]) for c in NB["cells"] if c["cell_type"] == "code"]
EMBEDDED = [m for s in SOURCES for m in re.findall(r'"""\n(.*?)"""', s, flags=re.S)]


def test_notebook_structure():
    assert NB["nbformat"] == 4
    assert NB["metadata"]["accelerator"] == "GPU"
    assert all(c["outputs"] == [] for c in NB["cells"] if c["cell_type"] == "code")


def test_notebook_embeds_configs():
    assert len(EMBEDDED) == 2


@pytest.mark.parametrize("yaml_text", EMBEDDED)
def test_embedded_configs_are_valid(yaml_text, tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(yaml_text, encoding="utf-8")
    load_config(p)


def test_notebook_only_calls_existing_modules():
    import importlib

    modules = {m for s in SOURCES for m in re.findall(r"-m (finetune\.\w+)", s)}
    assert modules >= {"finetune.train", "finetune.evaluate", "finetune.train_dpo"}
    for m in modules:
        importlib.import_module(m)


def test_token_never_goes_into_the_clone_url():
    clone_cell = next(s for s in SOURCES if "getpass" in s)
    assert "{token}@" not in clone_cell  # would be saved in .git/config
    assert "http.extraHeader" in clone_cell
    assert "result.stderr" not in clone_cell  # git errors may echo credentials
