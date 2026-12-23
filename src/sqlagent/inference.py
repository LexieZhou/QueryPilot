"""Batched greedy decoding for the compact schema linker."""
from __future__ import annotations

from time import perf_counter

from sqlagent.prompts import linker_prompt_ids


def decode_completion(tokenizer, tokens: list[int], eos_ids: set[int]) -> dict:
    """Count the first stop token, but exclude it and all subsequent padding from text."""
    for i, token in enumerate(tokens):
        if token in eos_ids:
            return {"prediction": tokenizer.decode(tokens[:i]), "generated_tokens": i + 1,
                    "finish_reason": "eos"}
    return {"prediction": tokenizer.decode(tokens), "generated_tokens": len(tokens),
            "finish_reason": "length"}


def generate_batch(model, tokenizer, prompts: list[list[int]], max_new_tokens: int):
    """Return only new tokens. All rows share the same left-padded prefix width."""
    import torch

    inputs = tokenizer.pad({"input_ids": prompts}, padding=True, padding_side="left",
                           return_attention_mask=True, return_tensors="pt").to(model.device)
    width = inputs["input_ids"].shape[1]
    with torch.inference_mode():
        outputs = model.generate(
            input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
            do_sample=False, num_beams=1, max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
        )
    # Copy to CPU before stopping the batch timer so asynchronous work is included.
    return outputs[:, width:].tolist()


def infer_linker(model, tokenizer, examples, schemas, *, variant: str, batch_size: int,
                 max_seq_length: int, max_new_tokens: int):
    """Yield one raw prediction per example, preserving input order and invalid JSON."""
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or [tokenizer.eos_token_id])
    for start in range(0, len(examples), batch_size):
        rows = examples[start:start + batch_size]
        prompts = []
        for row in rows:
            ids = linker_prompt_ids(tokenizer, schemas[row["db_id"]], row["question"], variant)
            if len(ids) + max_new_tokens > max_seq_length:
                raise ValueError(f"{row['example_id']}: {len(ids)} prompt + {max_new_tokens} new "
                                 f"tokens exceeds the limit of {max_seq_length}")
            prompts.append(ids)

        before = perf_counter()
        completions = generate_batch(model, tokenizer, prompts, max_new_tokens)
        elapsed = perf_counter() - before
        for row, prompt, tokens in zip(rows, prompts, completions, strict=True):
            yield {
                "example_id": row["example_id"], "db_id": row["db_id"],
                **decode_completion(tokenizer, tokens, eos_ids),
                "prompt_tokens": len(prompt), "batch_index": start // batch_size,
                "batch_latency_s": elapsed,
            }
