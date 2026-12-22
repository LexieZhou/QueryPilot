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

For example, `SELECT COUNT(*) FROM farm` produces `{"farm": []}`. Keep `gold_sql` and `schema_links` out of model inputs when evaluating the linker.

## What we will measure

The [benchmark plan](plan.md#benchmark) starts with Spider databases held out from training. SNAILS Native and Least are reserved for testing generalization. We will compare full-schema SQL generation, predicted schema selection, tool use and GRPO, with a gold-schema control to isolate linker errors.

The key question is whether a shorter SQL prompt saves time **after including the linker**. We will report execution accuracy, join-key recall, SQL-stage and total tokens, tool calls, end-to-end latency and cost. Results will be linked to recorded runs.
