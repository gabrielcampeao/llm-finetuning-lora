"""The statistics and the resume check of scripts/compare_recipes.py (no training)."""

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / "scripts" / "compare_recipes.py"
spec = importlib.util.spec_from_file_location("compare_recipes", SCRIPT)
recipes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recipes)


def answers(right, total=1000):
    return "1" * right + "0" * (total - right)


def test_change_is_clear_when_every_seed_agrees():
    mean, low, high = recipes.paired_change([answers(500)] * 5, [answers(600)] * 5)
    assert mean == pytest.approx(0.1)
    assert 0.05 < low < mean < high < 0.15


def test_seeds_that_disagree_widen_the_interval():
    base = [answers(500)] * 5
    steady = recipes.paired_change(base, [answers(520)] * 5)
    shaky = recipes.paired_change(base, [answers(n) for n in (580, 460, 560, 470, 530)])
    assert steady[0] == pytest.approx(shaky[0])
    assert steady[1] > 0
    assert shaky[1] < 0


def test_results_from_other_settings_are_refused(tmp_path):
    path = tmp_path / "deep" / "results.json"
    first = recipes.load_results(path, epochs=5)
    recipes.save_results(path, first)
    assert recipes.load_results(path, epochs=5) == json.loads(path.read_text(encoding="utf-8"))
    with pytest.raises(SystemExit, match="other settings"):
        recipes.load_results(path, epochs=3)
