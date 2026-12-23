"""Build schema-linking JSONL from Spider 1.0."""
import argparse
from pathlib import Path

from sqlagent.spider import prepare_spider

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw/spider/spider_data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.1, help="Fraction of databases")
    args = parser.parse_args()

    try:
        manifest = prepare_spider(
            args.raw_dir, args.output_dir, seed=args.seed, val_fraction=args.val_fraction
        )
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    print(f"Read {manifest['input_count']} Spider examples.")
    for split, dbs in manifest["db_ids"].items():
        print(f"{split}: {len(dbs)} databases, {manifest['kept'][split]} examples, "
              f"{manifest['with_join_keys'][split]} with join keys")
    print(f"Excluded by reason: {manifest['excluded']}")
    print(f"Wrote JSONL and split_manifest.json to {args.output_dir}")


if __name__ == "__main__":
    main()
