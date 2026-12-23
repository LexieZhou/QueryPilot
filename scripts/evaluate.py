"""Score raw linker predictions by example_id against prepared Spider JSONL."""
import argparse
from functools import lru_cache
from pathlib import Path

from sqlagent.evaluate import read_index, score_predictions
from sqlagent.schema import load_spider_tables

ROOT = Path(__file__).resolve().parents[1]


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
    schemas = load_spider_tables(args.tables)
    count = token_counter(args.tokenizer) if args.tokenizer else None
    score_predictions(examples, predictions, schemas, args.output_dir, args.tokenizer, count)


if __name__ == "__main__":
    main()
