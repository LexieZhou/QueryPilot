"""Try the shared S0 linker prompt on a few BIRD dev questions."""
import argparse
import json
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from sqlagent.prompts import linker_prompt_ids
from sqlagent.schema import load_spider_tables


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--questions", default="data/raw/bird/dev_20240627/dev.json")
    ap.add_argument("--tables", default="data/raw/bird/dev_20240627/dev_tables.json")
    ap.add_argument("--n", type=int, default=3)
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(device).eval()

    dbs = load_spider_tables(args.tables)
    with open(args.questions, encoding="utf-8") as f:
        examples = json.load(f)
    for ex in examples[: args.n]:
        ids = linker_prompt_ids(tok, dbs[ex["db_id"]], ex["question"], "S0")
        inputs = torch.tensor([ids], device=device)
        t0 = time.time()
        out = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                             max_new_tokens=128, do_sample=False)
        text = tok.decode(out[0, len(ids):], skip_special_tokens=True)
        print(f"--- [{ex['db_id']}] {ex['question']}")
        print(f"prompt_tokens={len(ids)}  latency={time.time() - t0:.1f}s")
        print("gold SQL:", ex["SQL"])
        print("model   :", text.strip())


if __name__ == "__main__":
    main()
