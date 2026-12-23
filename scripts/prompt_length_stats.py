"""Compare schema lengths and measure actual Qwen3 linker sequences on prepared Spider splits."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

from sqlagent.lengths import distribution, measure_split, sequence_limits
from sqlagent.prompts import VARIANTS
from sqlagent.schema import load_spider_tables, serialize_s1, serialize_s2

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
SPIDER = RAW / "spider/spider_data"
SNAILS_TABLES = RAW / "snails/SNAILS/db/schema-tables-json/spider_format"

DATASETS = {
    "bird_train": (RAW / "bird/train/train_tables.json", RAW / "bird/train/train.json"),
    "bird_dev": (RAW / "bird/dev_20240627/dev_tables.json", RAW / "bird/dev_20240627/dev.json"),
    "snails_native": (SNAILS_TABLES / "snails_tables_Native.json", None),
}


def describe(stats, count):
    percentiles = "  ".join(f"{key}={stats[key]:5d}" for key in ("p50", "p90", "p99", "max"))
    over = "  ".join(f">{n}={k / count:.1%}" for n, k in stats["over"].items())
    return f"{percentiles}  {over}"


def schema_report(tok, name, schemas, counts, top):
    """Compare the original compact and DDL serializers independently of experiment IDs."""
    dbs = sorted(schemas)
    print(f"\n=== {name}: {len(dbs)} databases (schema only)")
    if counts:
        # A partial download or version mismatch can name databases the tables file lacks.
        missing = sorted(set(counts) - set(schemas))
        if missing:
            shown = ", ".join(missing[:5]) + (", ..." if len(missing) > 5 else "")
            print(f"  skipped {sum(counts[db] for db in missing)} examples from "
                  f"{len(missing)} databases missing from the tables file: {shown}")
            counts = Counter({db: n for db, n in counts.items() if db in schemas})
    if counts:
        print(f"  {counts.total()} examples")
    sizes = {}
    for label, fn in (("compact", serialize_s1), ("DDL with types and keys", serialize_s2)):
        sizes[label] = {
            db: len(tok.encode(fn(schemas[db]), add_special_tokens=False)) for db in dbs
        }
        lengths = sizes[label]
        print(f"  {label} per database: {describe(distribution(lengths.values()), len(dbs))}")
        if counts:
            weighted = (lengths[db] for db in counts.elements())
            print(f"  {label} per example:  {describe(distribution(weighted), counts.total())}")
    compact, ddl = sizes.values()
    ratios = [ddl[db] / compact[db] for db in dbs if compact[db]]
    if ratios:
        print(f"  DDL/compact ratio: median={median(ratios):.2f}  max={max(ratios):.2f}")
    if top:
        print(f"  longest {top} (compact / DDL tokens, #columns):")
    for db in sorted(dbs, key=ddl.get, reverse=True)[:top]:
        print(f"    {db:40s} {compact[db]:6d} / {ddl[db]:6d}  {schemas[db].num_columns} cols")


def spider_report(tok, args, max_seq_length):
    schemas = load_spider_tables(SPIDER / "tables.json")
    report = {"tokenizer": args.tokenizer, "variant": args.variant,
              "configured_max_seq_length": max_seq_length, "splits": {}}
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        path = args.processed_dir / f"spider_{split}.jsonl"
        with path.open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        if any(row["split"] != split for row in rows):
            raise ValueError(f"Unexpected split in {path}")
        name = f"spider_{split}"
        counts = Counter(row["db_id"] for row in rows)
        schema_report(tok, name, {db: schemas[db] for db in counts}, counts, args.top)
        lengths, stats = measure_split(tok, schemas, rows, args.variant)
        stats["over_configured_limit"] = sum(r["sequence"] > max_seq_length for r in lengths)
        report["splits"][split] = stats
        print(f"\n=== {name}: {len(rows)} linker examples ({args.variant})")
        for key in ("schema", "prompt", "completion", "sequence"):
            print(f"  {key:12s} {describe(stats[key], len(rows))}")
        print(f"  {stats['over_configured_limit']} sequences exceed the configured {max_seq_length} tokens")
        for r in sorted(lengths, key=lambda r: -r["sequence"])[:args.top]:
            print(f"    {r['example_id']} {r['db_id']}  {r['prompt']} + {r['completion']} = {r['sequence']}")
        if args.output_dir:
            with (args.output_dir / f"{name}_lengths.jsonl").open("w", encoding="utf-8") as f:
                for row in lengths:
                    f.write(json.dumps(row) + "\n")

    report.update(sequence_limits(report["splits"]))
    print(f"\nSuggested max_seq_length={report['recommended_max_seq_length']} (train + validation)")
    print(f"Training alone fits in {report['train_only_max_seq_length']} tokens.")
    if args.output_dir:
        path = args.output_dir / "length_summary.json"
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    import yaml
    from transformers import AutoTokenizer

    settings = yaml.safe_load((ROOT / "configs/sft/linker.yaml").read_text(encoding="utf-8"))
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokenizer", default=settings["model_name_or_path"])
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--dataset", choices=["all", "spider", *DATASETS], default="all")
    ap.add_argument("--variant", choices=VARIANTS, default=settings["variant"], help="Spider linker experiment")
    ap.add_argument("--processed-dir", type=Path, default=ROOT / "data/processed")
    ap.add_argument("--output-dir", type=Path, help="Save Spider lengths and summary")
    args = ap.parse_args()

    if args.top < 0:
        ap.error("--top must be nonnegative")
    run_spider = args.dataset in ("all", "spider")
    if run_spider:
        paths = [SPIDER / "tables.json", args.processed_dir / "spider_train.jsonl",
                 args.processed_dir / "spider_val.jsonl"]
        if missing := next((p for p in paths if not p.is_file()), None):
            message = f"Missing {missing}. Run scripts/prepare_spider.py first."
            if args.dataset == "spider":
                ap.error(message)
            print(f"[spider] skipped. {message}")
            run_spider = False

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    if run_spider:
        spider_report(tok, args, settings["max_seq_length"])

    for name, (tables_path, questions_path) in DATASETS.items():
        if args.dataset not in ("all", name):
            continue
        if not tables_path.exists():
            print(f"[{name}] skipped, missing {tables_path}")
            continue
        counts = None
        if questions_path and questions_path.exists():
            with questions_path.open(encoding="utf-8") as f:
                counts = Counter(ex["db_id"] for ex in json.load(f))
        schema_report(tok, name, load_spider_tables(tables_path), counts, args.top)


if __name__ == "__main__":
    main()
