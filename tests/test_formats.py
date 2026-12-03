"""Chat format support (OpenAI and Amazon Bedrock style records)."""

import json

import pytest

from finetune.data import build_prompt, load_jsonl, parse_record


def test_openai_style_with_system_role():
    rec = parse_record(
        {
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "Hi?"},
                {"role": "assistant", "content": "Hello."},
            ]
        },
        1,
    )
    assert rec == {"system": "Be brief.", "instruction": "Hi?", "input": "", "output": "Hello."}


def test_bedrock_style_with_top_level_system():
    rec = parse_record(
        {
            "system": "Be brief.",
            "messages": [
                {"role": "user", "content": "Hi?"},
                {"role": "assistant", "content": "Hello."},
            ],
        },
        1,
    )
    assert rec["system"] == "Be brief."


def test_system_appears_in_prompt():
    prompt = build_prompt({"system": "Be brief.", "instruction": "Hi?", "input": ""})
    assert prompt.startswith("### System:\nBe brief.\n\n### Instruction:\nHi?")


def test_no_system_block_when_empty():
    assert "### System" not in build_prompt({"system": "", "instruction": "Hi?", "input": ""})


@pytest.mark.parametrize(
    "messages",
    [
        [{"role": "user", "content": "a"}],  # no answer
        [{"role": "assistant", "content": "a"}, {"role": "user", "content": "b"}],  # wrong order
        [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"},
            {"role": "user", "content": "c"},
            {"role": "assistant", "content": "d"},
        ],  # multi turn
    ],
)
def test_unsupported_turn_layouts_are_rejected(messages):
    with pytest.raises(ValueError, match="exactly one user turn"):
        parse_record({"messages": messages}, 3)


def test_unknown_role_is_rejected():
    with pytest.raises(ValueError, match="unknown role 'tool'"):
        parse_record({"messages": [{"role": "tool", "content": "x"}]}, 1)


def test_messages_must_be_a_list_of_objects():
    with pytest.raises(ValueError, match="list of objects"):
        parse_record({"messages": "hello"}, 1)


def test_empty_assistant_answer_is_rejected():
    with pytest.raises(ValueError, match="missing fields \\['output'\\]"):
        parse_record(
            {
                "messages": [
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "  "},
                ]
            },
            1,
        )


def test_chat_sample_file_loads():
    records = load_jsonl("data/support_chat_sample.jsonl")
    assert len(records) == 3
    assert records[1]["system"].startswith("Reply with one word")


def test_both_formats_can_be_mixed_in_one_file(tmp_path):
    p = tmp_path / "mixed.jsonl"
    rows = [
        {"instruction": "A", "output": "B"},
        {"messages": [{"role": "user", "content": "C"}, {"role": "assistant", "content": "D"}]},
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    assert [r["output"] for r in load_jsonl(p)] == ["B", "D"]
