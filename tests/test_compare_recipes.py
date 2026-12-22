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


def write_data(folder, text="a"):
    (folder / "seed0").mkdir(parents=True, exist_ok=True)
    (folder / "seed0" / "train.jsonl").write_text(text, encoding="utf-8")


def test_results_from_other_settings_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(recipes, "DATA", tmp_path / "data")
    write_data(tmp_path / "data")
    path = tmp_path / "deep" / "results.json"
    first = recipes.load_results(path, epochs=5)
    recipes.save_results(path, first)
    assert recipes.load_results(path, epochs=5) == json.loads(path.read_text(encoding="utf-8"))
    with pytest.raises(SystemExit, match="other settings"):
        recipes.load_results(path, epochs=3)
    with monkeypatch.context() as other:
        other.setitem(recipes.TRAINING, "batch_size", 8)
        with pytest.raises(SystemExit, match="other settings"):
            recipes.load_results(path, epochs=5)
    write_data(tmp_path / "data", "b")
    with pytest.raises(SystemExit, match="other settings"):
        recipes.load_results(path, epochs=5)


def test_missing_data_is_reported_before_any_training(tmp_path, monkeypatch):
    monkeypatch.setattr(recipes, "DATA", tmp_path / "nothing")
    with pytest.raises(SystemExit, match="lora-public-data"):
        recipes.load_results(tmp_path / "results.json", epochs=5)


def search(accuracy_of):
    scores = {}
    while (rate := recipes.next_rate([1, 3, 10, 30], scores)) is not None:
        scores[f"{rate:g}"] = accuracy_of[rate]
    return list(scores)


def test_rate_search_moves_toward_the_better_side_and_stops():
    assert search({1: 0.5, 3: 0.8, 10: 0.9, 30: 0.0}) == ["3", "10", "30"]
    assert search({1: 0.9, 3: 0.8, 10: 0.7, 30: 0.0}) == ["3", "10", "1"]


def test_rate_search_goes_down_when_both_middle_rates_blow_up():
    assert search({1: 0.7, 3: 0.0, 10: 0.0, 30: 0.0}) == ["3", "10", "1"]


def test_rate_search_accepts_runs_from_a_full_search():
    done = {"1": 0.5, "3": 0.8, "10": 0.9, "30": 0.0}
    assert recipes.next_rate([1, 3, 10, 30], done) is None
