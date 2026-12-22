import json

import pytest

from finetune.data import load_jsonl
from finetune.public_data import INSTRUCTION, build_splits, intent_name, write_splits

NAMES = ["card_arrival", "Refund_not_showing_up", "reverted_card_payment?"]


def rows(texts_by_label):
    return [
        {"text": text, "label": label} for label, texts in texts_by_label.items() for text in texts
    ]


TRAIN = rows({n: [f"question {n} {i}" for i in range(6)] for n in range(3)})
TEST = rows({0: ["Question 0 1?", "new one"], 1: ["another"], 2: ["last"]})


def test_intent_names_are_plain_words():
    assert [intent_name(n) for n in NAMES] == [
        "card arrival",
        "refund not showing up",
        "reverted card payment",
    ]


def test_test_messages_are_removed_from_training_and_kept_in_the_test():
    train, test = build_splits(TRAIN, TEST, NAMES, per_intent=5, seed=0)
    assert len(test) == len(TEST)
    assert "question 0 1" not in {r["input"] for r in train}
    assert test[0] == {
        "instruction": INSTRUCTION,
        "input": "Question 0 1?",
        "output": "card arrival",
    }


def test_every_intent_gets_the_same_number_of_examples():
    train, _ = build_splits(TRAIN, TEST, NAMES, per_intent=4, seed=0)
    outputs = [r["output"] for r in train]
    assert {name: outputs.count(name) for name in set(outputs)} == {
        "card arrival": 4,
        "refund not showing up": 4,
        "reverted card payment": 4,
    }


def test_repeated_training_messages_count_once():
    repeated = [*TRAIN, {"text": "QUESTION 1 0!", "label": 1}]
    train, _ = build_splits(repeated, TEST, NAMES, per_intent=5, seed=0)
    assert len({r["input"].lower().strip("!") for r in train}) == len(train)


def test_same_seed_gives_the_same_split():
    first = build_splits(TRAIN, TEST, NAMES, per_intent=3, seed=1)
    assert first == build_splits(TRAIN, TEST, NAMES, per_intent=3, seed=1)
    assert first != build_splits(TRAIN, TEST, NAMES, per_intent=3, seed=2)


def test_too_many_examples_per_intent_is_an_error():
    with pytest.raises(ValueError, match="card arrival has only 5"):
        build_splits(TRAIN, TEST, NAMES, per_intent=6, seed=0)


def test_written_files_load_as_a_dataset(tmp_path):
    train, test = build_splits(TRAIN, TEST, NAMES, per_intent=3, seed=0)
    write_splits(tmp_path / "bank", train, test)
    assert len(load_jsonl(tmp_path / "bank" / "train.jsonl")) == 9
    line = (tmp_path / "bank" / "test.jsonl").read_text(encoding="utf-8").splitlines()[0]
    assert json.loads(line)["output"] == "card arrival"
