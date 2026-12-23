"""Single-turn Qwen3 prompts and completion-only labels for the schema linker."""
from __future__ import annotations

import json
from dataclasses import dataclass

from sqlagent.schema import Schema, serialize_s1

VARIANTS = ("S0", "S1", "S2", "S3")
LINKER_SYSTEM = (
    "Select the tables and columns needed to answer the question with SQL. "
    "Include columns used for filtering, joining, grouping and ordering, even when they "
    "are absent from the result. Include both sides of each join and any bridge tables. "
    "Use the exact names from the schema without SQL quoting. "
    "For a table referenced without specific columns, as in COUNT(*), use an empty list. "
    'Return only a JSON object mapping table names to arrays of column names, '
    'for example {"table_a":["column_a"],"table_b":[]}.'
)


def linker_schema(schema: Schema, variant: str = "S1") -> str:
    """S0 and S1 share a prompt. S2 adds only types and S3 adds only keys."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown linker variant: {variant}")
    return serialize_s1(schema, include_types=variant == "S2", include_keys=variant == "S3")


def linker_messages(schema: Schema, question: str, variant: str = "S1") -> list[dict[str, str]]:
    """Inference has no access to reference SQL, schema links or join annotations."""
    user = f"Schema:\n{linker_schema(schema, variant)}\n\nQuestion: {question}"
    return [{"role": "system", "content": LINKER_SYSTEM}, {"role": "user", "content": user}]


def linker_prompt_ids(tokenizer, schema: Schema, question: str, variant: str = "S1") -> list[int]:
    return tokenizer.apply_chat_template(
        linker_messages(schema, question, variant),
        tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False,
    )


@dataclass
class LinkerSequence:
    prompt_ids: list[int]
    completion_ids: list[int]

    @property
    def input_ids(self) -> list[int]:
        return self.prompt_ids + self.completion_ids

    @property
    def labels(self) -> list[int]:
        return [-100] * len(self.prompt_ids) + self.completion_ids


def encode_linker_sft(
    tokenizer, schema: Schema, question: str, schema_links: dict[str, list[str]], variant: str = "S1"
) -> LinkerSequence:
    """Use the exact generation prefix, then supervise compact JSON through the first EOS."""
    prompt = linker_prompt_ids(tokenizer, schema, question, variant)
    target = json.dumps(schema_links, ensure_ascii=False, separators=(",", ":"))
    completion = tokenizer.encode(target, add_special_tokens=False)
    if tokenizer.eos_token_id is None or tokenizer.eos_token_id in completion:
        raise ValueError("A linker target needs one unambiguous end-of-sequence token")
    return LinkerSequence(prompt, completion + [tokenizer.eos_token_id])
