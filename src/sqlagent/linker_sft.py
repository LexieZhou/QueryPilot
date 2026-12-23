"""Prepare completion-only training examples and right-pad each mini-batch."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from sqlagent.evaluate import read_index
from sqlagent.prompts import encode_linker_sft

# The files PEFT loads. Its generated README is left out because it does not change the model.
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def sha256_file(path: Path) -> str:
    """Hash in chunks so large weight files are never read into memory at once."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def adapter_checksums(adapter_dir: str | Path) -> dict[str, str]:
    """Identify a saved LoRA adapter by its weights and settings, so a later overwrite is visible."""
    adapter_dir = Path(adapter_dir)
    missing = [name for name in ADAPTER_FILES if not (adapter_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{adapter_dir} is missing {', '.join(missing)}")
    return {name: sha256_file(adapter_dir / name) for name in ADAPTER_FILES}


def load_splits(processed_dir: Path, limit: int | None = None) -> dict[str, list[dict]]:
    """Check complete splits before restricting the number of examples for a smoke run."""
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    splits = {}
    for name in ("train", "val"):
        path = processed_dir / f"spider_{name}.jsonl"
        rows = read_index(path)
        if not rows or any(r["source"] != "spider" or r["split"] != name for r in rows.values()):
            raise ValueError(f"Expected nonempty Spider {name} split in {path}")
        splits[name] = rows

    if splits["train"].keys() & splits["val"].keys():
        raise ValueError("Duplicate example IDs across train and validation")
    train_dbs, val_dbs = ({r["db_id"] for r in rows.values()} for rows in splits.values())
    if overlap := train_dbs & val_dbs:
        raise ValueError(f"Overlapping train and validation databases: {sorted(overlap)}")
    return {name: list(rows.values())[:limit] for name, rows in splits.items()}


def encode_split(tokenizer, schemas, rows, max_seq_length: int) -> list[dict]:
    """Reuse the exact inference prefix. Never truncate a target or drop its EOS."""
    features = []
    for row in rows:
        seq = encode_linker_sft(tokenizer, schemas[row["db_id"]], row["question"],
                                row["schema_links"], "S1")
        ids = seq.input_ids
        if len(ids) > max_seq_length:
            raise ValueError(f"{row['example_id']}: {len(ids)} tokens exceeds limit {max_seq_length}")
        features.append({"input_ids": ids, "labels": seq.labels})
    return features


@dataclass
class LinkerCollator:
    pad_token_id: int

    def __call__(self, features: list[dict]):
        import torch

        width = max(len(f["input_ids"]) for f in features)
        ids, labels, masks = [], [], []
        for feature in features:
            length = len(feature["input_ids"])
            padding = width - length
            ids.append(feature["input_ids"] + [self.pad_token_id] * padding)
            labels.append(feature["labels"] + [-100] * padding)
            masks.append([1] * length + [0] * padding)
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(labels),
                "attention_mask": torch.tensor(masks)}
