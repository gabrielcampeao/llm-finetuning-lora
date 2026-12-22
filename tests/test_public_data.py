import json

import pytest

from finetune.data import load_jsonl
from finetune.public_data import INSTRUCTION, build_splits, intent_name, write_splits

NAMES = ["card_arrival", "Refund_not_showing_up", "reverted_card_payment?"]


def split(train=None, per_intent=3, seed=0, validation=0):
    return build_splits(train or TRAIN, TEST, NAMES, per_intent, seed, validation)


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
    splits = split(per_intent=5)
    train, test = splits["train"], splits["test"]
    assert len(test) == len(TEST)
    assert "question 0 1" not in {r["input"] for r in train}
    assert test[0] == {
        "instruction": INSTRUCTION,
        "input": "Question 0 1?",
        "output": "card arrival",
    }


def test_every_intent_gets_the_same_number_of_examples():
    train = split(per_intent=4)["train"]
    outputs = [r["output"] for r in train]
    assert {name: outputs.count(name) for name in set(outputs)} == {
        "card arrival": 4,
        "refund not showing up": 4,
        "reverted card payment": 4,
    }


def test_validation_has_new_messages_and_leaves_the_training_file_alone():
    splits = split(per_intent=3, validation=2)
    assert splits["train"] == split(per_intent=3)["train"]
    assert len(splits["validation"]) == 6
    seen = {r["input"] for r in splits["train"] + splits["test"]}
    assert not seen & {r["input"] for r in splits["validation"]}


def test_validation_counts_toward_the_examples_an_intent_needs():
    with pytest.raises(
        ValueError, match="only 5 usable messages, not 4 for training and 2 for validation"
    ):
        split(per_intent=4, validation=2)


def test_repeated_training_messages_count_once():
    repeated = [*TRAIN, {"text": "QUESTION 1 0!", "label": 1}]
    train = split(repeated, per_intent=5)["train"]
    assert len({r["input"].lower().strip("!") for r in train}) == len(train)


def test_same_seed_gives_the_same_split():
    first = split(seed=1)
    assert first == split(seed=1)
    assert first != split(seed=2)


def test_too_many_examples_per_intent_is_an_error():
    with pytest.raises(ValueError, match="card arrival has only 5"):
        split(per_intent=6)


def test_written_files_load_as_a_dataset(tmp_path):
    write_splits(tmp_path / "bank", split(validation=1))
    assert len(load_jsonl(tmp_path / "bank" / "validation.jsonl")) == 3
    assert len(load_jsonl(tmp_path / "bank" / "train.jsonl")) == 9
    line = (tmp_path / "bank" / "test.jsonl").read_text(encoding="utf-8").splitlines()[0]
    assert json.loads(line)["output"] == "card arrival"
