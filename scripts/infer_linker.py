"""Generate and score S0 or S1 schema links on prepared Spider validation examples."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

from sqlagent.evaluate import read_index, score_predictions
from sqlagent.inference import infer_linker
from sqlagent.linker_sft import adapter_checksums
from sqlagent.schema import load_spider_tables

ROOT = Path(__file__).resolve().parents[1]


def main():
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/eval/linker.yaml")
    parser.add_argument("--examples", type=Path, default=ROOT / "data/processed/spider_val.jsonl")
    parser.add_argument("--tables", type=Path, default=ROOT / "data/raw/spider/spider_data/tables.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", help="Override the base model for a smoke run")
    parser.add_argument("--adapter", help="Load a trained PEFT linker adapter for S1")
    parser.add_argument("--limit", type=int, help="Generate and score only the first N examples")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.model:
        config["model_name_or_path"] = args.model
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    for key in ("max_seq_length", "max_new_tokens", "batch_size"):
        if not isinstance(config[key], int) or config[key] < 1:
            parser.error(f"{key} must be a positive integer")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Choose an empty output directory to keep runs separate")

    examples = list(read_index(args.examples).values())[:args.limit]
    if not examples or any(row["split"] != "val" or "join_keys" not in row for row in examples):
        parser.error("Expected prepared validation examples with join_keys")
    schemas = load_spider_tables(args.tables)
    model_name = config["model_name_or_path"]
    variant = "S1" if args.adapter else "S0"
    adapter_sha256 = None
    if args.adapter:
        # Hash before loading so run.json names the exact weights behind every S1 score.
        try:
            adapter_sha256 = adapter_checksums(args.adapter)
        except FileNotFoundError as exc:
            parser.error(f"--adapter must be a local PEFT adapter directory: {exc}")

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    set_seed(config["seed"])
    device = args.device or ("cuda" if torch.cuda.is_available() else
                             "mps" if torch.backends.mps.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model.to(device).eval()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions = {}
    started = perf_counter()
    with (args.output_dir / "predictions.jsonl").open("x", encoding="utf-8") as f:
        for pred in infer_linker(model, tokenizer, examples, schemas, variant=variant,
                                 batch_size=config["batch_size"], max_seq_length=config["max_seq_length"],
                                 max_new_tokens=config["max_new_tokens"]):
            predictions[pred["example_id"]] = pred
            f.write(json.dumps(pred, ensure_ascii=False) + "\n")
            if len(predictions) % config["batch_size"] == 0 or len(predictions) == len(examples):
                f.flush()
                print(f"{variant} {len(predictions)}/{len(examples)}", flush=True)
    elapsed = perf_counter() - started
    rows = predictions.values()
    run = {
        **config, "variant": variant, "adapter": args.adapter, "adapter_sha256": adapter_sha256,
        "do_sample": False,
        "model_revision": getattr(model.config, "_commit_hash", None),
        "device": device, "hardware": torch.cuda.get_device_name() if device == "cuda" else platform.machine(),
        "dtype": str(dtype), "torch": torch.__version__, "transformers": transformers.__version__,
        "examples": len(examples), "limit": args.limit,
        "examples_sha256": hashlib.sha256(args.examples.read_bytes()).hexdigest(),
        "tables_sha256": hashlib.sha256(args.tables.read_bytes()).hexdigest(),
        "prompt_tokens": sum(row["prompt_tokens"] for row in rows),
        "generated_tokens": sum(row["generated_tokens"] for row in rows),
        "length_stops": sum(row["finish_reason"] == "length" for row in rows),
        "inference_seconds": elapsed, "seconds_per_example": elapsed / len(examples),
    }
    (args.output_dir / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    score_predictions({row["example_id"]: row for row in examples}, predictions, schemas,
                      args.output_dir, model_name,
                      lambda text: len(tokenizer.encode(text, add_special_tokens=False)))


if __name__ == "__main__":
    main()
