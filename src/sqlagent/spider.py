"""Prepare database-disjoint Spider examples for supervised schema linking."""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import sqlglot

from sqlagent.parse_sql import SQLParseError, SchemaLinks, extract_links
from sqlagent.schema import Schema, load_spider_tables

ROOT = Path(__file__).resolve().parents[2]


def split_databases(db_ids: set[str], seed: int, val_fraction: float) -> dict[str, list[str]]:
    """Sample databases before filtering examples, independently of source row order."""
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1 (exclusive)")
    if len(db_ids) < 2:
        raise ValueError("Need at least two databases for a disjoint split")
    n_val = min(len(db_ids) - 1, max(1, round(len(db_ids) * val_fraction)))
    val = set(random.Random(seed).sample(sorted(db_ids), n_val))
    return {"train": sorted(db_ids - val), "val": sorted(val)}


def _target(links: SchemaLinks, schema: Schema) -> dict[str, list[str]]:
    """Use schema order and spelling, retaining tables with no explicit column references."""
    target = {}
    for table in schema.tables:
        if table.name in links.tables:
            target[table.name] = [
                col.name for col in table.columns if f"{table.name}.{col.name}" in links.columns
            ]
    grouped = {f"{table}.{col}" for table, cols in target.items() for col in cols}
    if links.unresolved or set(target) != links.tables or grouped != links.columns:
        raise ValueError(f"Inconsistent schema links for {schema.db_id}: {links.to_dict()}")
    return target


def _database_paths(raw_dir: Path, db_ids: set[str]) -> dict[str, str]:
    """Use portable paths in the checkout and absolute paths for external datasets."""
    database_dir = raw_dir.resolve() / "database"
    paths = {}
    for db in sorted(db_ids):
        path = database_dir / db / f"{db}.sqlite"
        if not path.is_file():
            raise FileNotFoundError(path)
        paths[db] = (path.relative_to(ROOT) if path.is_relative_to(ROOT) else path).as_posix()
    return paths


def _write_outputs(output_dir: Path, records: dict[str, list[dict]], manifest: dict) -> None:
    """Finish all serialization before replacing any previous outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as tmp:
        staging = Path(tmp)
        for name, rows in records.items():
            with (staging / f"spider_{name}.jsonl").open("w", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        manifest_path = staging / "split_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        for path in staging.glob("*.jsonl"):
            path.replace(output_dir / path.name)
        manifest_path.replace(output_dir / manifest_path.name)


def prepare_spider(
    raw_dir: Path, output_dir: Path, *, seed: int = 42, val_fraction: float = 0.1
) -> dict:
    """Write train, validation, exclusions and a manifest. Never train on dev or train_others."""
    examples = json.loads((raw_dir / "train_spider.json").read_text(encoding="utf-8"))
    schemas = load_spider_tables(raw_dir / "tables.json")
    db_ids = {ex["db_id"] for ex in examples}
    splits = split_databases(db_ids, seed, val_fraction)
    if set(splits["train"]) & set(splits["val"]):
        raise ValueError("Train and validation databases overlap")
    # Only use the official dev IDs for leakage detection.
    dev = json.loads((raw_dir / "dev.json").read_text(encoding="utf-8"))
    if overlap := db_ids & {ex["db_id"] for ex in dev}:
        raise ValueError(f"Training source overlaps Spider dev: {sorted(overlap)}")
    if missing := db_ids - schemas.keys():
        raise ValueError(f"Missing Spider schemas: {sorted(missing)}")

    db_paths = _database_paths(raw_dir, db_ids)
    val_ids = set(splits["val"])
    records = {"train": [], "val": []}
    excluded = []
    for index, ex in enumerate(examples):
        db = ex["db_id"]
        split = "val" if db in val_ids else "train"
        # The original row index survives reseeding, filtering and prompt changes.
        row = {
            "example_id": f"spider:train_spider:{index}",
            "source": "spider",
            "split": split,
            "db_id": db,
            "db_path": db_paths[db],
            "question": ex["question"],
            "gold_sql": ex["query"],
        }
        try:
            links = extract_links(ex["query"], schemas[db])
        except SQLParseError as exc:
            excluded.append({**row, "reason": "parse_error", "error": str(exc)})
            continue
        if links.unresolved:
            excluded.append({**row, "reason": "unresolved", "links": links.to_dict()})
            continue
        target = _target(links, schemas[db])
        join_keys = {}
        for table, columns in target.items():
            keys = [col for col in columns if f"{table}.{col}" in links.join_keys]
            if keys:
                join_keys[table] = keys
        records[split].append({**row, "schema_links": target, "join_keys": join_keys})

    manifest = {
        "source": "train_spider.json",
        "sha256": {
            name: hashlib.sha256((raw_dir / name).read_bytes()).hexdigest()
            for name in ("train_spider.json", "tables.json")
        },
        "sqlglot_version": sqlglot.__version__,
        "seed": seed,
        "val_fraction": val_fraction,
        "db_ids": splits,
        "input_count": len(examples),
        "kept": {split: len(rows) for split, rows in records.items()},
        "with_join_keys": {
            split: sum(bool(row["join_keys"]) for row in rows) for split, rows in records.items()
        },
        "excluded": dict(Counter(row["reason"] for row in excluded)),
    }
    _write_outputs(output_dir, {**records, "excluded": excluded}, manifest)
    return manifest
