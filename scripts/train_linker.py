"""Fine-tune an S1 schema-linking LoRA on the prepared Spider training split."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import yaml

from sqlagent.linker_sft import LinkerCollator, adapter_checksums, encode_split, load_splits
from sqlagent.schema import load_spider_tables

ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/sft/linker.yaml")
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--tables", type=Path, default=ROOT / "data/raw/spider/spider_data/tables.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", help="Override the base model or use a local snapshot")
    parser.add_argument("--limit", type=int, help="Use the first N rows of each split")
    parser.add_argument("--max-steps", type=int, help="Override epochs with N optimizer steps")
    parser.add_argument("--batch-size", type=int, help="Override both train and eval batch sizes")
    parser.add_argument("--gradient-accumulation-steps", type=int)
    parser.add_argument("--prepare-only", action="store_true", help="Check data without loading weights")
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Choose an empty output directory to keep runs separate")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config["variant"] != "S1":
        parser.error("This trainer and the adapter inference path use S1")
    if args.model:
        config["model_name_or_path"] = args.model
    overrides = {
        "max_steps": args.max_steps,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
    }
    for key, value in overrides.items():
        if value is not None:
            if value < 1:
                parser.error(f"{key} must be positive")
            config["training"][key] = value
    return args, config


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def train(config, tokenizer, features, output_dir, run):
    import peft
    import torch
    import transformers
    import trl
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, set_seed
    from trl import SFTConfig, SFTTrainer

    set_seed(config["training"]["seed"])
    cuda = torch.cuda.is_available()
    dtype = torch.bfloat16 if cuda or torch.backends.mps.is_available() else torch.float32
    # Labels already mark the exact prompt boundary. TRL must not reformat or pack rows.
    args = SFTConfig(
        output_dir=str(output_dir), **config["training"], bf16=cuda, report_to="none",
        max_length=config["max_seq_length"], dataset_kwargs={"skip_prepare_dataset": True},
        packing=False, prediction_loss_only=True, logging_first_step=True, dataloader_pin_memory=cuda,
    )
    model = AutoModelForCausalLM.from_pretrained(config["model_name_or_path"], dtype=dtype)
    model.config.use_cache = False
    trainer = SFTTrainer(
        model=model, args=args, processing_class=tokenizer,
        peft_config=peft.LoraConfig(task_type="CAUSAL_LM", **config["lora"]),
        train_dataset=Dataset.from_list(features["train"]),
        eval_dataset=Dataset.from_list(features["val"]),
        data_collator=LinkerCollator(tokenizer.pad_token_id),
    )
    trainable, total = trainer.model.get_nb_trainable_parameters()
    run.update({
        "model_revision": getattr(model.config, "_commit_hash", None),
        "device": str(args.device), "dtype": str(dtype),
        "hardware": torch.cuda.get_device_name() if cuda else platform.machine(),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "trl": trl.__version__, "peft": peft.__version__,
        "trainable_parameters": trainable, "total_parameters": total,
    })
    write_json(output_dir / "run.json", run)
    trainer.model.print_trainable_parameters()
    result = trainer.train()
    trainer.model.save_pretrained(output_dir / "adapter")
    trainer.save_state()
    # Inference records the same hashes, so each S1 result can be matched to this run.
    run["adapter_sha256"] = adapter_checksums(output_dir / "adapter")
    run.update({"global_step": result.global_step, "train_metrics": result.metrics,
                "evaluations": [log for log in trainer.state.log_history if "eval_loss" in log]})
    write_json(output_dir / "run.json", run)


def main():
    args, config = parse_args()
    from transformers import AutoTokenizer

    splits = load_splits(args.processed_dir, args.limit)
    schemas = load_spider_tables(args.tables)
    tokenizer = AutoTokenizer.from_pretrained(config["model_name_or_path"])
    features, stats = {}, {}
    for name, rows in splits.items():
        data = encode_split(tokenizer, schemas, rows, config["max_seq_length"])
        features[name] = data
        path = args.processed_dir / f"spider_{name}.jsonl"
        stats[name] = {
            "examples": len(data), "databases": len({row["db_id"] for row in rows}),
            "max_length": max(len(f["input_ids"]) for f in data),
            "supervised_tokens": sum(x != -100 for f in data for x in f["labels"]),
            "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        print(name, stats[name], flush=True)
    run = {"config": config, "limit": args.limit, "prepare_only": args.prepare_only,
           "tables_sha256": hashlib.sha256(args.tables.read_bytes()).hexdigest(), "splits": stats}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "run.json", run)
    if not args.prepare_only:
        train(config, tokenizer, features, args.output_dir, run)


if __name__ == "__main__":
    main()
