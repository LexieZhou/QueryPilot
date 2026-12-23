"""Score raw linker predictions by example_id against prepared Spider JSONL."""
import argparse
import json
from functools import lru_cache
from pathlib import Path

from sqlagent.evaluate import evaluate_example, summarize
from sqlagent.schema import load_spider_tables

ROOT = Path(__file__).resolve().parents[1]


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


def token_counter(name: str):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)

    @lru_cache(maxsize=1024)
    def count(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False))

    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True, help="JSONL with example_id and prediction")
    parser.add_argument("--examples", type=Path, default=ROOT / "data/processed/spider_val.jsonl")
    parser.add_argument("--tables", type=Path, default=ROOT / "data/raw/spider/spider_data/tables.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", help="Hugging Face tokenizer name or directory to measure compression")
    args = parser.parse_args()

    examples = read_index(args.examples)
    predictions = read_index(args.predictions)
    if extra := predictions.keys() - examples.keys():
        parser.error(f"{len(extra)} unexpected prediction IDs, including {min(extra)}")
    if any("join_keys" not in row for row in examples.values()):
        parser.error("Missing join_keys. Rebuild examples with scripts/prepare_spider.py")
    schemas = load_spider_tables(args.tables)
    count = token_counter(args.tokenizer) if args.tokenizer else None
    scores = []
    for key, row in examples.items():
        raw = predictions.get(key, {}).get("prediction")
        scores.append(evaluate_example(row, raw, schemas[row["db_id"]], count_tokens=count))

    summary = summarize(scores)
    summary["tokenizer"] = args.tokenizer
    summary["missing_predictions"] = len(examples) - len(predictions)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "scores.jsonl").open("w", encoding="utf-8") as f:
        for score in scores:
            f.write(json.dumps(score, ensure_ascii=False) + "\n")
    report = json.dumps(summary, indent=2)
    (args.output_dir / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
