# QueryPilot

QueryPilot is a work in progress on **end-to-end text-to-SQL with a small language model**. The goal is to answer a natural-language question over SQLite, show the SQL and its results, and explain how the model recovered from missing information.

## How the system will work

One Qwen3-1.7B base model will switch between two LoRA adapters trained with supervised fine-tuning (SFT).

1. **Schema linking.** Given the question and full schema, the first adapter selects relevant tables and columns as JSON.
2. **SQL generation and recovery.** The second adapter gets the question, selected schema and a directory of table names. It can look up missing columns, sample rows and try queries before returning SQL. A read-only executor runs the final query.
3. **Training for efficiency.** Starting from the SQL agent trained with demonstrations, we will compare two GRPO rewards. One scores correct results. The other also rewards using fewer tools on correct answers.

For example, the linker might select customer names and order amounts but miss the customer ID needed to join the tables. The agent can inspect the two tables, recover the key and check its query. The planned Streamlit demo will replay real runs, including failures, without a live GPU.

## Try the parser today

Use Python 3.11 from the repository root. The unit tests and example below need no dataset, model download or GPU.

```bash
conda create -n schemalink python=3.11
conda activate schemalink
python -m pip install sqlglot pytest
python -m pip install -e .
python -m pytest -q -m "not data"
```

Extract training labels from a reference query with the [schema loader](src/sqlagent/schema.py) and [SQL parser](src/sqlagent/parse_sql.py).

```python
from sqlagent.parse_sql import extract_links
from sqlagent.schema import Column, Schema, Table

schema = Schema("shop", [
    Table("customers", [Column("id"), Column("name")]),
    Table("orders", [Column("customer_id"), Column("amount")]),
])
sql = """
    SELECT c.name, SUM(o.amount)
    FROM customers AS c JOIN orders AS o ON c.id = o.customer_id
    GROUP BY c.id, c.name
"""
print(extract_links(sql, schema).to_dict())
```

```text
{'tables': ['customers', 'orders'], 'columns': ['customers.id', 'customers.name', 'orders.amount', 'orders.customer_id'], 'unresolved': []}
```

These references come from **known SQL**. Predicting them from a question is the next training milestone.

### Optional dataset checks

The [download script](scripts/download_data.sh) fetches Spider, BIRD dev, BIRD train metadata and SNAILS artifacts into `data/raw/`. It downloads multiple datasets even for a Spider-first experiment. Tests that require missing datasets are skipped.

```bash
python -m pip install -r requirements.txt
bash scripts/download_data.sh
python -m pytest -q -rs
```

### Prepare Spider schema-linking data

With Spider 1.0 extracted under `data/raw/spider/spider_data/`, run the [preparation script](scripts/prepare_spider.py) from the repository root.

```bash
python scripts/prepare_spider.py --seed 42 --val-fraction 0.1
```

The [builder](src/sqlagent/spider.py) splits the databases in `train_spider.json` before extracting labels. It checks for overlap with official dev using database IDs only. Each example ID uses the original zero-based row index, so it stays fixed across splits and prompt variants. Database paths are relative to the repository root for the default layout.

The command replaces these four files in `data/processed/`. Use `--output-dir` to keep a separate run.

| File | Contents |
| --- | --- |
| `spider_train.jsonl` | Training questions, database paths, reference SQL and grouped schema links |
| `spider_val.jsonl` | The same fields for held-out databases |
| `spider_excluded.jsonl` | Entire examples with parse errors or unresolved references, including diagnostics |
| `split_manifest.json` | Seed, validation fraction, database lists, input checksums, SQLGlot version and counts |

For example, `SELECT COUNT(*) FROM farm` produces `{"farm": []}`. Each row also has a separate `join_keys` mapping. The customer query above has `{"customers": ["id"], "orders": ["customer_id"]}` as its join keys. The parser follows comparisons across aliases in `ON` and `WHERE`, including `USING` after SQLGlot qualification. It skips single-table filters and derived keys it cannot trace through a direct projection. Keep `gold_sql`, `schema_links` and `join_keys` out of model inputs.

### Measure linker prompts

After preparing Spider, run the length check with the [S1 settings](configs/sft/linker.yaml). This needs the tokenizer and its chat template. It runs on CPU without model weights.

```bash
python scripts/prompt_length_stats.py --dataset spider --output-dir outputs/lengths-s1
```

The [prompt builder](src/sqlagent/prompts.py) uses Qwen3's native chat template with thinking disabled. S0 and S1 share an identical input containing the instructions, full compact schema and question. Use `--variant S2` to add column types or `--variant S3` to add primary and foreign keys. The schema-only DDL comparison includes both.

The script saves `length_summary.json` and per-example lengths keyed by `example_id` for both splits. Prompt length includes the assistant prefix. The training sequence adds compact target JSON and one EOS token. Only these added tokens receive training loss.

| Spider split | S1 sequences | Median tokens | P99 tokens | Maximum tokens |
| --- | ---: | ---: | ---: | ---: |
| Train | 6,290 | 227 | 562 | 591 |
| Validation | 709 | 260 | 1,143 | 1,161 |

These measurements use Qwen3-1.7B and split seed 42. A shared limit of 2,048 covers both splits. To run the native template test offline, set `QWEN_TOKENIZER` to a local tokenizer directory and run `python -m pytest tests/test_prompts.py`.

### Run the schema linker

After preparing Spider, use the [inference script](scripts/infer_linker.py) with an empty output directory. The first command checks the pipeline on the first ten validation questions. The second runs the full S0 baseline on a CUDA GPU with bfloat16 support.

```bash
python scripts/infer_linker.py --model Qwen/Qwen3-0.6B --limit 10 --batch-size 2 \
    --output-dir outputs/s0-smoke
python scripts/infer_linker.py --device cuda --output-dir outputs/s0
```

The [default settings](configs/eval/linker.yaml) use Qwen3-1.7B, greedy decoding, batches of eight and up to 128 generated tokens. The script checks that each prompt plus the generation budget fits in 2,048 tokens. For S1, install PEFT and pass `--adapter path/to/checkpoint` with a new output directory. Keep the base model and validation split fixed.

| File | Contents |
| --- | --- |
| `predictions.jsonl` | Raw responses, example IDs, prompt and generated token counts, stop reasons and batch timings |
| `run.json` | Model settings, device, input checksums, token totals and elapsed inference time |
| `scores.jsonl` | Per-question diagnostics and validated selections |
| `summary.json` | Aggregate metrics for the requested examples only |

Generated token counts include the first EOS and exclude padding. Each row records its batch's latency, so count it once per batch. The run timer includes prompt building, generation, decoding and prediction writes. It excludes model loading and scoring.

### Train and evaluate the S1 adapter

The [trainer](scripts/train_linker.py) uses TRL and PEFT. After installing the local requirements and preparing Spider, check both splits without loading model weights.

```bash
python scripts/train_linker.py --prepare-only --output-dir outputs/s1-check
```

The [data pipeline](src/sqlagent/linker_sft.py) checks that the splits share no database or example IDs before applying any sample limit. It rejects sequences over 2,048 tokens. Each batch is right-padded to its longest sequence. Only the compact JSON target and its EOS contribute to the loss.

For a local smoke run, train on two examples and reload the exported adapter for the same ten questions as the S0 smoke run. The local check used Transformers 5.20.2, TRL 1.20.0 and PEFT 0.22.0.

```bash
python -m pip install trl peft
python scripts/train_linker.py --model Qwen/Qwen3-0.6B --limit 2 --max-steps 2 \
    --batch-size 1 --gradient-accumulation-steps 1 --output-dir outputs/s1-smoke-train
python scripts/infer_linker.py --model Qwen/Qwen3-0.6B --limit 10 --batch-size 2 \
    --adapter outputs/s1-smoke-train/adapter --output-dir outputs/s1-smoke
```

For the full experiment, run S0 above, then use the [S1 settings](configs/sft/linker.yaml) on one bfloat16-capable CUDA GPU. Start with a short pilot in a separate output directory using `--max-steps` to estimate runtime and memory.

```bash
python scripts/train_linker.py --output-dir outputs/s1-train
python scripts/infer_linker.py --device cuda --adapter outputs/s1-train/adapter \
    --output-dir outputs/s1
```

The defaults train a rank-16 LoRA for two epochs at a starting learning rate of `1e-4`. Each optimizer step accumulates four batches of four examples on one GPU. The trainer measures validation loss and writes a checkpoint each epoch. It exports the final adapter in `adapter/` and records settings, split checksums and metrics in `run.json`. See `trainer_state.json` for the loss history.

Compare `outputs/s0/summary.json` and `outputs/s1/summary.json` on the same 709 validation questions. Check strict JSON validity alongside table and column F1, join-key recall and compression. A valid response can still select the wrong identifiers.

### Score existing linker predictions

Save one JSON object per line with the prepared example ID and the raw model response as a string. For example, a line in `outputs/s0/predictions.jsonl` could look like this.

```json
{"example_id": "spider:train_spider:16", "prediction": "{\"farm\": []}"}
```

```bash
python scripts/evaluate.py --predictions outputs/s0/predictions.jsonl \
    --output-dir outputs/s0 --tokenizer Qwen/Qwen3-1.7B
```

The [evaluator](src/sqlagent/evaluate.py) defaults to `data/processed/spider_val.jsonl`. Pass `--examples` for another split. It writes diagnostics and cleaned selections to `scores.jsonl` and aggregate metrics to `summary.json`.

- Missing or malformed predictions score zero. Valid JSON must map unique table names to arrays of strings. Markdown code fences invalidate a response. Duplicate or unexpected example IDs stop the run.
- Table and column precision, recall and F1 are averaged per question. Two empty column sets match only if the tables match. Columns are identified by table and name. Unknown identifiers reduce precision and are removed from the downstream selection. The hallucination rate is the fraction of all questions with at least one unknown identifier.
- Join-key recall averages the fraction of gold key columns recovered per question, only for questions with annotated keys.
- With `--tokenizer`, compression averages `1 - selected_tokens / full_tokens` over valid responses using compact S1 schema text. Check `compression_examples` for the denominator. Prompt overhead and the table directory are excluded. Omit the flag to score without Transformers.

## What we will measure

The [benchmark plan](plan.md#benchmark) starts with Spider databases held out from training. SNAILS Native and Least are reserved for testing generalization. We will compare full-schema SQL generation, predicted schema selection, tool use and GRPO, with a gold-schema control to isolate linker errors.

The key question is whether a shorter SQL prompt saves time **after including the linker**. We will report execution accuracy, join-key recall, SQL-stage and total tokens, tool calls, end-to-end latency and cost. Results will be linked to recorded runs.
