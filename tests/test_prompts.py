import json
import os

import pytest

from sqlagent.lengths import distribution, measure_split, sequence_limits
from sqlagent.prompts import encode_linker_sft, linker_messages, linker_prompt_ids, linker_schema
from sqlagent.schema import Column, ForeignKey, Schema, Table

SCHEMA = Schema(
    "shop",
    [
        Table("Customer", [Column("ID", "number"), Column("Full Name", "text")], ["ID"]),
        Table("Orders", [Column("customer_id", "number")]),
    ],
    [ForeignKey("Orders", "customer_id", "Customer", "ID")],
)
QUESTION = "How many orders are there?"
GOLD = {"Orders": []}


class CharacterTokenizer:
    """Test template arguments and token boundaries without loading Transformers."""

    eos_token_id = -1

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(map(ord, text))

    def apply_chat_template(self, messages, *, tokenize, return_dict, add_generation_prompt, enable_thinking):
        assert tokenize and not return_dict and add_generation_prompt and not enable_thinking
        assert [msg["role"] for msg in messages] == ["system", "user"]
        return list(map(ord, "".join(m["content"] for m in messages) + "<assistant>"))


def test_variants_change_only_requested_schema_metadata():
    s0 = linker_messages(SCHEMA, QUESTION, "S0")
    assert s0 == linker_messages(SCHEMA, QUESTION, "S1")
    assert s0[1]["content"] == (
        "Schema:\nCustomer(ID, `Full Name`)\nOrders(customer_id)\n\nQuestion: " + QUESTION
    )
    types = linker_schema(SCHEMA, "S2")
    keys = linker_schema(SCHEMA, "S3")
    assert "ID number" in types and "`Full Name` text" in types and "KEY" not in types
    assert "PRIMARY KEY (ID)" in keys and "FOREIGN KEY (customer_id) REFERENCES Customer(ID)" in keys
    assert "number" not in keys and "text" not in keys
    with pytest.raises(ValueError, match="variant"):
        linker_schema(SCHEMA, "S4")


def test_completion_only_labels_and_inference_prefix():
    tok = CharacterTokenizer()
    prefix = linker_prompt_ids(tok, SCHEMA, QUESTION, "S0")
    seq = encode_linker_sft(tok, SCHEMA, QUESTION, GOLD)
    assert seq.prompt_ids == prefix
    assert seq.completion_ids == list(map(ord, '{"Orders":[]}')) + [tok.eos_token_id]
    assert seq.input_ids == prefix + seq.completion_ids
    assert seq.labels == [-100] * len(prefix) + seq.completion_ids
    assert len(seq.labels) == len(seq.input_ids)


def test_length_statistics_use_whole_sequence_and_preserve_ids():
    tok = CharacterTokenizer()
    rows = [
        {"example_id": str(i), "db_id": "shop", "question": QUESTION + "?" * i,
         "schema_links": GOLD, "gold_sql": "unused" * 500, "join_keys": {"private": ["key"]}}
        for i in range(2)
    ]
    lengths, stats = measure_split(tok, {"shop": SCHEMA}, rows, "S1")
    assert stats["examples"] == 2 and stats["databases"] == 1
    assert [r["example_id"] for r in lengths] == ["0", "1"]
    assert lengths[0]["prompt"] == len(linker_prompt_ids(tok, SCHEMA, QUESTION))
    assert lengths[0]["schema"] == len(linker_schema(SCHEMA))
    assert all(r["sequence"] == r["prompt"] + r["completion"] for r in lengths)
    assert stats["sequence"]["max"] == lengths[0]["sequence"] + 1
    assert "gold_sql" not in lengths[0] and "schema_links" not in lengths[0]


def test_thresholds_include_exact_fit_and_account_for_longer_validation():
    train = distribution([512, 1024])
    val = distribution([1025])
    assert train["over"]["512"] == 1 and train["over"]["1024"] == 0
    assert train["p50"] == 512 and train["p99"] == 1024
    limits = sequence_limits({"train": {"sequence": train}, "val": {"sequence": val}})
    assert limits == {"train_only_max_seq_length": 1024, "recommended_max_seq_length": 2048}


@pytest.mark.data
def test_native_qwen_template_matches_completion_mask():
    path = os.environ.get("QWEN_TOKENIZER")
    if not path:
        pytest.skip("Set QWEN_TOKENIZER to a local Qwen3 tokenizer directory")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    for variant in ("S1", "S2", "S3"):
        seq = encode_linker_sft(tok, SCHEMA, QUESTION, GOLD, variant)
        messages = linker_messages(SCHEMA, QUESTION, variant)
        messages.append({"role": "assistant", "content": json.dumps(GOLD, separators=(",", ":"))})
        native = tok.apply_chat_template(messages, tokenize=True, return_dict=False,
                                         enable_thinking=False, add_generation_prompt=False)
        # The template emits a separator newline after the assistant EOS.
        assert native[-2] == tok.eos_token_id and tok.decode(native[-1:]) == "\n"
        assert native[:-1] == seq.input_ids
        assert seq.labels == [-100] * len(seq.prompt_ids) + native[len(seq.prompt_ids):-1]
        assert json.loads(tok.decode(seq.completion_ids[:-1])) == GOLD
