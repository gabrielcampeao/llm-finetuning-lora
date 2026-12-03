"""Property based tests: check rules that must hold for ANY input, not just examples.

Hypothesis generates hundreds of random strings per test, including empty text,
unicode and odd whitespace, which is where hand written examples miss bugs.
"""

from hypothesis import given
from hypothesis import strategies as st

from finetune.data import STOP_MARKER, build_prompt, clean_generation, parse_record
from finetune.metrics import exact_match, normalize, token_f1

text = st.text(max_size=200)
word_text = st.text(alphabet=st.characters(categories=("L", "Nd")), min_size=1, max_size=30)


@given(text)
def test_normalize_is_idempotent(s):
    assert normalize(normalize(s)) == normalize(s)


@given(text, text)
def test_exact_match_is_symmetric_and_binary(a, b):
    assert exact_match(a, b) == exact_match(b, a)
    assert exact_match(a, b) in (0.0, 1.0)


@given(text, text)
def test_token_f1_is_bounded(a, b):
    assert 0.0 <= token_f1(a, b) <= 1.0


@given(word_text)
def test_token_f1_of_identical_answers_is_one(s):
    assert token_f1(s, s) == 1.0


@given(text)
def test_clean_generation_never_leaks_template(s):
    assert STOP_MARKER not in clean_generation(s)


@given(text)
def test_clean_generation_is_idempotent(s):
    assert clean_generation(clean_generation(s)) == clean_generation(s)


@given(word_text, text, word_text)
def test_any_valid_record_round_trips(instruction, input_, output):
    rec = parse_record({"instruction": instruction, "input": input_, "output": output}, 1)
    assert rec["output"] == output
    assert build_prompt(rec).endswith("### Response:\n")
