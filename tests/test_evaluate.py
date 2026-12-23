import json
import subprocess
import sys
from pathlib import Path

import pytest

from sqlagent.evaluate import evaluate_example, summarize
from sqlagent.schema import Column, Schema, Table, serialize_s1

SCHEMA = Schema("shop", [
    Table("Customer", [Column("ID"), Column("name"), Column("city")]),
    Table("Orders", [Column("customer_id"), Column("amount")]),
])
EXAMPLE = {
    "example_id": "shop:1",
    "db_id": "shop",
    "schema_links": {"Customer": ["ID", "name"], "Orders": ["customer_id", "amount"]},
    "join_keys": {"Customer": ["ID"], "Orders": ["customer_id"]},
}
COUNT = {**EXAMPLE, "example_id": "shop:2", "schema_links": {"Orders": []}, "join_keys": {}}


def score(raw, example=EXAMPLE):
    return evaluate_example(example, raw, SCHEMA)


def test_perfect_case_insensitive_deduplicated():
    raw = '{"CUSTOMER":["Name","id","ID"],"orders":["amount","CUSTOMER_ID"]}'
    result = score(raw)
    assert result["json_valid"] and result["selected"] == EXAMPLE["schema_links"]
    assert result["table_f1"] == result["column_f1"] == result["join_key_recall"] == 1
    assert summarize([result])["hallucination_rate"] == 0


def test_partial_match_and_unknown_identifiers():
    result = score('{"customer":["ID","city","absent","ABSENT"],"Fake":["ID"]}')
    assert result["json_valid"]
    assert result["selected"] == {"Customer": ["ID", "city"]}
    assert result["unknown_tables"] == ["Fake"]
    assert result["unknown_columns"] == [("customer", "absent"), ("Fake", "ID")]
    assert result["table_precision"] == result["table_recall"] == result["table_f1"] == 0.5
    assert result["column_precision"] == result["column_recall"] == result["column_f1"] == 0.25
    assert result["join_key_recall"] == 0.5
    assert summarize([result])["hallucination_rate"] == 1


def test_table_only_and_no_keys():
    perfect = score('{"orders":[]}', COUNT)
    assert perfect["column_f1"] == perfect["table_f1"] == 1
    assert perfect["join_key_recall"] is None
    assert summarize([perfect])["join_key_recall"] is None
    assert score('{"Orders":["amount"]}', COUNT)["column_f1"] == 0
    assert score('{}')["table_f1"] == 0


@pytest.mark.parametrize("raw", ['{}', '{"Customer":[]}', '{"Orders":[],"Fake":[]}'])
def test_table_only_gold_rewards_columns_only_with_matching_tables(raw):
    result = score(raw, COUNT)
    assert result["json_valid"]
    assert result["column_precision"] == result["column_recall"] == result["column_f1"] == 0


@pytest.mark.parametrize("raw", [
    None, "", "{", "null", "[]", "answer: {}", '{"Orders":"amount"}',
    '{"Customer":["ID"],"Orders":[1]}', '{"Orders":[],"orders":["amount"]}',
])
def test_invalid_prediction_always_fails(raw):
    result = score(raw)
    assert not result["json_valid"] and result["error"]
    assert result["selected"] == {}
    assert result["column_f1"] == result["table_f1"] == result["join_key_recall"] == 0
    assert score(raw, COUNT)["column_f1"] == 0


def test_macro_averages_include_failures_and_skip_unannotated_joins():
    report = summarize([
        score(json.dumps(EXAMPLE["schema_links"])), score(None), score('{"Orders":[]}', COUNT)
    ])
    assert report["examples"] == 3 and report["invalid_predictions"] == 1
    assert report["table_f1"] == report["column_f1"] == report["json_validity"] == 2 / 3
    assert report["with_join_keys"] == 2 and report["join_key_recall"] == 0.5


def test_compression_uses_valid_selection_and_same_serialization():
    texts = []

    def count(text):
        texts.append(text)
        return len(text)

    raw = '{"Orders":[],"unknown":[],"customer":["name","bogus"]}'
    result = evaluate_example(EXAMPLE, raw, SCHEMA, count_tokens=count)
    assert texts == [serialize_s1(SCHEMA), "Customer(name)\nOrders()"]
    assert result["schema_compression"] == 1 - len(texts[1]) / len(texts[0])
    assert summarize([result])["selected_schema_tokens"] == len(texts[1])


def test_invalid_predictions_are_left_out_of_compression():
    valid = evaluate_example(EXAMPLE, '{"Orders":["amount"]}', SCHEMA, count_tokens=len)
    for raw in (None, "{"):
        invalid = evaluate_example(EXAMPLE, raw, SCHEMA, count_tokens=len)
        assert invalid["schema_compression"] is invalid["selected_schema_tokens"] is None
        assert invalid["full_schema_tokens"] == len(serialize_s1(SCHEMA))
    report = summarize([valid, invalid])
    assert report["compression_examples"] == 1
    assert report["schema_compression"] == valid["schema_compression"] < 1
    assert report["full_schema_tokens"] == valid["full_schema_tokens"]
    assert report["selected_schema_tokens"] == valid["selected_schema_tokens"]
    assert summarize([invalid])["schema_compression"] is None


def test_bad_gold_is_not_a_model_failure():
    with pytest.raises(ValueError, match="outside gold"):
        score("{}", {**COUNT, "join_keys": {"Orders": ["amount"]}})
    with pytest.raises(ValueError, match="Schema mismatch"):
        score("{}", {**COUNT, "db_id": "other"})


def test_cli_aligns_by_id_and_counts_missing_predictions(tmp_path):
    tables = tmp_path / "tables.json"
    tables.write_text(json.dumps([{
        "db_id": "shop", "table_names_original": ["Customer", "Orders"],
        "column_names_original": [[-1, "*"], [0, "ID"], [0, "name"], [1, "customer_id"], [1, "amount"]],
        "column_types": ["text"] * 5, "primary_keys": [], "foreign_keys": [],
    }]))
    gold = tmp_path / "gold.jsonl"
    gold.write_text(json.dumps(EXAMPLE) + "\n" + json.dumps(COUNT) + "\n")
    pred = tmp_path / "pred.jsonl"
    line = json.dumps({"example_id": "shop:2", "prediction": '{"Orders":[]}'}) + "\n"
    pred.write_text(line)
    script = Path(__file__).resolve().parents[1] / "scripts/evaluate.py"
    cmd = [sys.executable, script, "--examples", gold, "--predictions", pred,
           "--tables", tables, "--output-dir", tmp_path]
    subprocess.run(cmd, check=True)
    report = json.loads((tmp_path / "summary.json").read_text())
    assert report["examples"] == 2 and report["missing_predictions"] == 1
    assert report["json_validity"] == report["table_f1"] == 0.5
    assert report["join_key_recall"] == 0
    pred.write_text(line * 2)
    assert subprocess.run(cmd, capture_output=True).returncode != 0
