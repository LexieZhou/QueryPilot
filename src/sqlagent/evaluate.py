"""Validate schema-linker JSON and score every prediction, including failures."""
from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from statistics import fmean

from sqlagent.schema import Schema, Table, serialize_s1

Links = dict[str, list[str]]


@dataclass
class Prediction:
    """Only selected identifiers may enter downstream schema context."""

    selected: Links = field(default_factory=dict)
    unknown_tables: list[str] = field(default_factory=list)
    unknown_columns: list[tuple[str, str]] = field(default_factory=list)
    error: str | None = None


def _unique_tables(pairs: list[tuple]) -> dict:
    # json.loads otherwise silently replaces earlier keys, hiding part of the prediction.
    seen = set()
    for name, _ in pairs:
        if name.lower() in seen:
            raise ValueError(f"Duplicate table: {name}")
        seen.add(name.lower())
    return dict(pairs)


def validate_prediction(raw: str | None, schema: Schema) -> Prediction:
    """Require a JSON object of string arrays. Keep known names even in mixed predictions."""
    if raw is None:
        return Prediction(error="Missing prediction")
    if not isinstance(raw, str):
        return Prediction(error="Expected raw JSON text")
    try:
        data = json.loads(raw, object_pairs_hook=_unique_tables)
    except (ValueError, RecursionError) as exc:
        return Prediction(error=str(exc))
    if not isinstance(data, dict) or not all(
        isinstance(cols, list) and all(isinstance(c, str) for c in cols)
        for cols in data.values()
    ):
        return Prediction(error="Expected an object mapping tables to lists of column names")

    result = Prediction()
    for name, cols in data.items():
        table = schema.table(name)
        if table is None:
            result.unknown_tables.append(name)
        known = set()
        seen = set()
        for col in cols:
            if col.lower() in seen:
                continue
            seen.add(col.lower())
            column = table.column(col) if table else None
            if column is None:
                result.unknown_columns.append((name, col))
            else:
                known.add(column.name)
        if table:
            result.selected[table.name] = [c.name for c in table.columns if c.name in known]
    return result


def _columns(links: Links) -> set[tuple[str, str]]:
    return {(table, col) for table, cols in links.items() for col in cols}


def _prf(name: str, hits: int, predicted: int, gold: int, valid: bool,
         empty_match: bool = True) -> dict:
    """Score one set. Invalid output always scores zero.

    Two empty sets score one only when `empty_match` holds. Column scoring sets it to
    whether the selected tables equal the gold tables, because a table-only gold link
    such as COUNT(*) would otherwise reward an empty or wrong-table prediction.
    """
    if not valid or (predicted == gold == 0 and not empty_match):
        precision = recall = f1 = 0.0
    elif predicted == gold == 0:
        precision = recall = f1 = 1.0
    else:
        precision = hits / predicted if predicted else 0.0
        recall = hits / gold if gold else 0.0
        f1 = 2 * hits / (predicted + gold)
    return {f"{name}_precision": precision, f"{name}_recall": recall, f"{name}_f1": f1}


def _compression(
    schema: Schema, selected: Links, count_tokens: Callable[[str], int], valid: bool,
) -> dict:
    """Measure S1 schema text only. Keep table-only links and schema order.

    Invalid output selects nothing, which would look like perfect compression, so its
    selected size and ratio are None and `summarize` leaves it out.
    """
    full = count_tokens(serialize_s1(schema))
    if not valid:
        return {"full_schema_tokens": full, "selected_schema_tokens": None,
                "schema_compression": None}
    tables = [
        Table(t.name, [c for c in t.columns if c.name in selected[t.name]])
        for t in schema.tables if t.name in selected
    ]
    kept = count_tokens(serialize_s1(Schema(schema.db_id, tables)))
    return {
        "full_schema_tokens": full,
        "selected_schema_tokens": kept,
        "schema_compression": 1 - kept / full if full else None,
    }


def evaluate_example(
    example: dict, raw: str | None, schema: Schema, *,
    count_tokens: Callable[[str], int] | None = None,
) -> dict:
    """Score a prepared example. Unknown names count against precision before filtering."""
    if example["db_id"] != schema.db_id:
        raise ValueError(f"Schema mismatch for {example['example_id']}")
    gold = example["schema_links"]
    gold_cols = _columns(gold)
    keys = _columns(example["join_keys"])
    if not keys <= gold_cols:
        raise ValueError(f"Join keys outside gold links for {example['example_id']}")

    pred = validate_prediction(raw, schema)
    valid = pred.error is None
    tables = set(pred.selected)
    cols = _columns(pred.selected)
    result = {
        "example_id": example["example_id"],
        "db_id": schema.db_id,
        "prediction": raw,
        "json_valid": valid,
        "error": pred.error,
        "selected": pred.selected,
        "unknown_tables": pred.unknown_tables,
        "unknown_columns": pred.unknown_columns,
        **_prf("table", len(tables.intersection(gold)),
               len(tables) + len(pred.unknown_tables), len(gold), valid),
        **_prf("column", len(cols & gold_cols),
               len(cols) + len(pred.unknown_columns), len(gold_cols), valid,
               empty_match=tables == set(gold) and not pred.unknown_tables),
        "join_key_recall": len(cols & keys) / len(keys) if keys else None,
    }
    if count_tokens is not None:
        result.update(_compression(schema, pred.selected, count_tokens, valid))
    return result


def summarize(scores: Iterable[dict]) -> dict:
    """Macro-average across questions, limiting join-key recall to annotated examples."""
    rows = list(scores)
    if not rows:
        raise ValueError("No examples to evaluate")
    joins = [r["join_key_recall"] for r in rows if r["join_key_recall"] is not None]
    summary = {
        "examples": len(rows),
        "invalid_predictions": sum(not r["json_valid"] for r in rows),
        "json_validity": fmean(r["json_valid"] for r in rows),
        "hallucination_rate": fmean(bool(r["unknown_tables"] or r["unknown_columns"]) for r in rows),
        "with_join_keys": len(joins),
        "join_key_recall": fmean(joins) if joins else None,
    }
    for kind in ("table", "column"):
        for metric in ("precision", "recall", "f1"):
            key = f"{kind}_{metric}"
            summary[key] = fmean(r[key] for r in rows)
    if "schema_compression" in rows[0]:
        # Token totals cover the same measured rows as the ratio, so they stay comparable.
        measured = [r for r in rows if r["schema_compression"] is not None]
        summary["compression_examples"] = len(measured)
        summary["schema_compression"] = (
            fmean(r["schema_compression"] for r in measured) if measured else None
        )
        for key in ("full_schema_tokens", "selected_schema_tokens"):
            summary[key] = sum(r[key] for r in measured)
    return summary


def read_index(path: Path) -> dict:
    rows = {}
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            row = json.loads(line)
            key = row["example_id"]
            if key in rows:
                raise ValueError(f"{path}:{line_no} duplicate example_id {key}")
            rows[key] = row
    return rows


def score_predictions(examples: dict, predictions: dict, schemas: dict[str, Schema],
                      output_dir: Path, tokenizer_name: str | None = None,
                      count_tokens: Callable[[str], int] | None = None) -> dict:
    """Score the requested examples in input order, including any missing responses."""
    if extra := predictions.keys() - examples.keys():
        raise ValueError(f"{len(extra)} unexpected prediction IDs, including {min(extra)}")
    if any("join_keys" not in row for row in examples.values()):
        raise ValueError("Missing join_keys. Rebuild examples with scripts/prepare_spider.py")
    scores = []
    for key, row in examples.items():
        raw = predictions.get(key, {}).get("prediction")
        scores.append(evaluate_example(row, raw, schemas[row["db_id"]], count_tokens=count_tokens))

    summary = summarize(scores)
    summary["tokenizer"] = tokenizer_name
    summary["missing_predictions"] = len(examples) - len(predictions)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "scores.jsonl").open("w", encoding="utf-8") as f:
        for score in scores:
            f.write(json.dumps(score, ensure_ascii=False) + "\n")
    report = json.dumps(summary, indent=2)
    (output_dir / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)
    return summary
