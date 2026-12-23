import json
from types import SimpleNamespace

import pytest

from sqlagent import inference
from sqlagent.evaluate import score_predictions
from sqlagent.schema import Column, Schema, Table

SCHEMAS = {"shop": Schema("shop", [Table("Orders", [Column("ID")])])}
ROWS = [
    {"db_id": "shop", "example_id": str(i), "question": "How many orders" + "?" * (i + 1),
     "gold_sql": "SECRET SQL", "schema_links": {"Orders": []}, "join_keys": {}}
    for i in range(3)
]
MODEL = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[0, 1]))


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        assert "SECRET" not in str(messages)
        assert "schema_links" not in str(messages) and "join_keys" not in str(messages)
        assert kwargs["enable_thinking"] is False
        return list(map(ord, messages[-1]["content"]))

    def decode(self, ids):
        return "".join(map(chr, ids))


def test_batches_keep_raw_responses_and_score_only_requested_rows(monkeypatch, tmp_path):
    valid = '{"Orders":[]}'
    fenced = "```json\n" + valid + "\n```"
    batches = []

    def generate(model, tokenizer, prompts, max_new_tokens):
        batches.append(len(prompts))
        if len(prompts) == 1:
            return [[ord("{")] * max_new_tokens]
        return [list(map(ord, valid)) + [1, 0, 0], list(map(ord, fenced)) + [0]]

    monkeypatch.setattr(inference, "generate_batch", generate)
    preds = list(inference.infer_linker(MODEL, Tokenizer(), ROWS, SCHEMAS, variant="S0",
                                        batch_size=2, max_seq_length=512, max_new_tokens=32))
    assert batches == [2, 1]
    assert [r["example_id"] for r in preds] == ["0", "1", "2"]
    assert [r["batch_index"] for r in preds] == [0, 0, 1]
    assert preds[1]["prompt_tokens"] == preds[0]["prompt_tokens"] + 1
    assert [r["prediction"] for r in preds] == [valid, fenced, "{" * 32]
    assert [r["finish_reason"] for r in preds] == ["eos", "eos", "length"]
    assert [r["generated_tokens"] for r in preds] == [len(valid) + 1, len(fenced) + 1, 32]
    assert all("gold_sql" not in r and "schema_links" not in r for r in preds)

    examples = {row["example_id"]: row for row in ROWS[:2]}
    predictions = {row["example_id"]: row for row in preds[:2]}
    summary = score_predictions(examples, predictions, SCHEMAS, tmp_path, "chars", len)
    assert summary == json.loads((tmp_path / "summary.json").read_text())
    assert summary["examples"] == 2 and summary["missing_predictions"] == 0
    assert summary["json_validity"] == summary["table_f1"] == 0.5
    assert summary["compression_examples"] == 1
    with pytest.raises(ValueError, match="unexpected prediction"):
        score_predictions(examples, {**predictions, "2": preds[2]}, SCHEMAS, tmp_path)


def test_overlong_prompt_fails_before_generation():
    with pytest.raises(ValueError, match="exceeds"):
        list(inference.infer_linker(MODEL, Tokenizer(), ROWS, SCHEMAS, variant="S1",
                                   batch_size=2, max_seq_length=40, max_new_tokens=32))


def test_generate_batch_slices_after_padded_width():
    torch = pytest.importorskip("torch")

    class Inputs(dict):
        def to(self, device):
            return self

    def pad(data, **kwargs):
        assert kwargs["padding_side"] == "left" and kwargs["return_attention_mask"]
        return Inputs(input_ids=torch.tensor([[0, 3], [4, 5]]),
                      attention_mask=torch.tensor([[0, 1], [1, 1]]))

    def generate(input_ids, attention_mask, **kwargs):
        assert not kwargs["do_sample"] and kwargs["num_beams"] == 1
        assert attention_mask.tolist() == [[0, 1], [1, 1]]
        return torch.cat([input_ids, torch.tensor([[6, 0], [7, 8]])], dim=1)

    model = SimpleNamespace(device="cpu", generate=generate)
    tokenizer = SimpleNamespace(pad=pad, pad_token_id=0)
    assert inference.generate_batch(model, tokenizer, [[3], [4, 5]], 2) == [[6, 0], [7, 8]]
