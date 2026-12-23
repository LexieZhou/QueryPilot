import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from sqlagent.linker_sft import LinkerCollator, adapter_checksums, encode_split, load_splits
from sqlagent.prompts import linker_prompt_ids
from sqlagent.schema import Column, Schema, Table

SCHEMA = Schema("shop", [Table("Orders", [Column("ID")])])
ROWS = [
    {"example_id": str(i), "source": "spider", "split": "train", "db_id": "shop",
     "question": question, "schema_links": links, "gold_sql": "PRIVATE", "join_keys": {}}
    for i, (question, links) in enumerate([
        ("Count orders", {"Orders": []}),
        ("List the IDs of all orders", {"Orders": ["ID"]}),
    ])
]


class Tokenizer:
    # Sharing the pad and stop IDs must not hide the true EOS.
    pad_token_id = eos_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        text = messages[-1]["content"]
        assert "PRIVATE" not in text and "schema_links" not in text
        return list(map(ord, text))

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(map(ord, text))


def write_split(directory: Path, split, rows):
    (directory / f"spider_{split}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_split_checks_precede_limiting(tmp_path):
    val = dict(ROWS[0], example_id="2", split="val", db_id="other")
    write_split(tmp_path, "train", ROWS)
    write_split(tmp_path, "val", [val])
    assert load_splits(tmp_path, 1) == {"train": ROWS[:1], "val": [val]}
    write_split(tmp_path, "val", [val, dict(val, example_id="3", db_id="shop")])
    with pytest.raises(ValueError, match="Overlapping"):
        load_splits(tmp_path, 1)
    write_split(tmp_path, "val", [dict(val, example_id="1")])
    with pytest.raises(ValueError, match="Duplicate"):
        load_splits(tmp_path)


@pytest.mark.parametrize("bad", [{"split": "val"}, {"source": "snails"}])
def test_reject_wrong_training_source_or_split(tmp_path, bad):
    write_split(tmp_path, "train", [{**ROWS[0], **bad}])
    with pytest.raises(ValueError, match="Spider train"):
        load_splits(tmp_path)


def test_collated_labels_match_every_completion_token_and_eos():
    pytest.importorskip("torch")
    tok = Tokenizer()
    features = encode_split(tok, {"shop": SCHEMA}, ROWS, 512)
    batch = LinkerCollator(tok.pad_token_id)(features)
    width = batch["input_ids"].shape[1]
    assert len(features[0]["input_ids"]) < width
    for i, row in enumerate(ROWS):
        prefix = linker_prompt_ids(tok, SCHEMA, row["question"], "S0")
        target = list(map(ord, json.dumps(row["schema_links"], separators=(",", ":")))) + [0]
        length = len(prefix) + len(target)
        pad = width - length
        assert batch["input_ids"][i].tolist() == prefix + target + [0] * pad
        assert batch["attention_mask"][i].tolist() == [1] * length + [0] * pad
        assert batch["labels"][i].tolist() == [-100] * len(prefix) + target + [-100] * pad


def test_overflow_fails_instead_of_truncating_eos():
    tok = Tokenizer()
    features = encode_split(tok, {"shop": SCHEMA}, ROWS, 512)
    longest = len(features[1]["input_ids"])
    assert encode_split(tok, {"shop": SCHEMA}, ROWS, longest) == features
    with pytest.raises(ValueError, match="1: .* exceeds"):
        encode_split(tok, {"shop": SCHEMA}, ROWS, longest - 1)


def test_adapter_checksums_cover_weights_and_settings_only(tmp_path):
    (tmp_path / "adapter_config.json").write_text('{"r": 16}')
    (tmp_path / "adapter_model.safetensors").write_bytes(b"weights" * 300_000)
    (tmp_path / "README.md").write_text("model card")
    first = adapter_checksums(tmp_path)
    assert first == {
        "adapter_config.json": hashlib.sha256(b'{"r": 16}').hexdigest(),
        "adapter_model.safetensors": hashlib.sha256(b"weights" * 300_000).hexdigest(),
    }
    (tmp_path / "README.md").write_text("regenerated card")
    assert adapter_checksums(tmp_path) == first
    (tmp_path / "adapter_model.safetensors").write_bytes(b"retrained")
    assert adapter_checksums(tmp_path)["adapter_model.safetensors"] != first["adapter_model.safetensors"]
    (tmp_path / "adapter_config.json").unlink()
    with pytest.raises(FileNotFoundError, match="adapter_config.json"):
        adapter_checksums(tmp_path)


def test_inference_rejects_adapter_without_weights_before_loading(tmp_path):
    tables = tmp_path / "tables.json"
    tables.write_text(json.dumps([{
        "db_id": "shop", "table_names_original": ["Orders"],
        "column_names_original": [[-1, "*"], [0, "ID"]], "column_types": ["text"] * 2,
        "primary_keys": [], "foreign_keys": [],
    }]))
    examples = tmp_path / "val.jsonl"
    examples.write_text(json.dumps(dict(ROWS[0], split="val")) + "\n")
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    script = Path(__file__).resolve().parents[1] / "scripts/infer_linker.py"
    result = subprocess.run(
        [sys.executable, script, "--examples", examples, "--tables", tables,
         "--adapter", adapter, "--output-dir", tmp_path / "run"],
        capture_output=True, text=True,
    )
    assert result.returncode == 2 and "adapter_model.safetensors" in result.stderr
    assert not (tmp_path / "run").exists()
