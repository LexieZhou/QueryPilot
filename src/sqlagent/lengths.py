"""Length distributions for untruncated linker prompts and training targets."""
from __future__ import annotations

from math import ceil

from sqlagent.prompts import encode_linker_sft, linker_schema

LIMITS = (512, 1024, 2048, 4096, 8192)


def distribution(lengths):
    """Nearest-rank percentiles and exact counts strictly above each length limit."""
    values = sorted(lengths)
    if not values:
        raise ValueError("Cannot measure an empty dataset")
    return {
        **{f"p{p}": values[ceil(len(values) * p / 100) - 1] for p in (50, 90, 99)},
        "max": values[-1],
        "over": {str(n): sum(v > n for v in values) for n in LIMITS},
    }


def measure_split(tok, schemas, rows, variant):
    """Record lengths only. Never truncate examples or include reference SQL in a prompt."""
    sizes = {}
    lengths = []
    for row in rows:
        db = row["db_id"]
        schema = schemas[db]
        if db not in sizes:
            sizes[db] = len(tok.encode(linker_schema(schema, variant), add_special_tokens=False))
        seq = encode_linker_sft(tok, schema, row["question"], row["schema_links"], variant)
        lengths.append({
            "example_id": row["example_id"], "db_id": db,
            "schema": sizes[db], "prompt": len(seq.prompt_ids),
            "completion": len(seq.completion_ids), "sequence": len(seq.input_ids),
        })
    stats = {key: distribution(r[key] for r in lengths)
             for key in ("schema", "prompt", "completion", "sequence")}
    return lengths, {"examples": len(lengths), "databases": len(sizes), **stats}


def sequence_limits(splits):
    """Choose the smallest measured bucket that preserves every complete sequence."""
    train = splits["train"]["sequence"]["max"]
    longest = max(train, splits["val"]["sequence"]["max"])
    return {
        "train_only_max_seq_length": next((n for n in LIMITS if n >= train), train),
        "recommended_max_seq_length": next((n for n in LIMITS if n >= longest), longest),
    }
