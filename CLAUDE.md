# QueryPilot contributor guide

Read [plan.md](plan.md) before starting a phase. It defines scope, experiment IDs and acceptance checks. Update its checkboxes as work lands. Keep [README.md](README.md) accurate about what a fresh checkout can run.

## Current task

Week 1 is in progress. `src/sqlagent/schema.py` and `src/sqlagent/parse_sql.py` are implemented and tested. Next, build database-disjoint Spider splits and convert gold SQL references into validated JSON targets for the schema linker. Implement linking metrics before training the first adapter. The zero-shot smoke script is a small BIRD example, not a benchmark.

## Architecture and training

- Share one Qwen3-1.7B base. Train a schema-linking LoRA and a separate SQL LoRA. Continue the SQL adapter with tool demonstrations, then fork that same agent checkpoint for the GRPO comparisons. Keep the linker fixed for these runs.
- The linker gets the question and full schema. Its JSON maps original table names to lists of column names. Validate against the schema. Record malformed JSON and invented identifiers.
- The SQL agent starts with the question, predicted schema and all table names. Full-schema baselines and gold-schema controls are defined in the plan. Never expose gold SQL or gold links in ordinary evaluation prompts.
- Use Qwen3 native `<tool_call>{json}</tool_call>` with `enable_thinking=False`. Allow at most five tool calls total across `get_schema`, `sample_rows` and `execute_sql`. A final SQL response ends the episode. The evaluator's final execution is outside the tool budget.
- Compare correctness `C` with `C * (1 - 0.05 * N)`. Count failed calls too. Only a valid final query with a matching result earns `C = 1`. Track linking quality separately.
- Compute SFT and GRPO loss only on model-generated tokens. Mask system, user and tool tokens. Test the mask token by token after chat-template changes.
- Use the same held-out questions and decoding settings across comparisons. Record raw predictions, traces, errors, per-stage tokens, latency and total cost including linking and adapter switching. Trace every published number to a config and run.

## Data and execution rules

- **Public repository.** Keep course release files (including `eval.py`, `sql_to_schema_links.py` and `schemas/`), team deliverables, PDFs, raw data, private traces, checkpoints, adapters, credentials and `.env` files out of Git. Use independent implementations and public datasets. Review any replay fixture for sharing rights and sensitive values.
- **Spider first.** Use `train_spider.json` for train/validation and reserve Spider dev for testing. Split by database, never by example. Verify disjoint database IDs and keep all derived examples with their source database.
- **SNAILS is test-only.** Pair Native and Least using SQLite gold SQL. Never use it for training, tuning, prompt selection or checkpoint selection. BIRD is optional. Drop its `evidence` and use real SQLite schemas for BIRD train labels.
- Use `Schema.table()` and `Table.column()` for case-insensitive lookup. Preserve canonical spelling. Keep unresolved links visible in diagnostics. Log errors, timeouts, empty gold results and exclusions with reasons. Count failed predictions in evaluation.
- Open all dataset databases through `sqlagent.schema.connect_readonly`. Enforce query validation, a timeout and bounded tool output in the executor. Compare complete results for scoring. Never grade from the preview.

## Workflow

- One step per branch (`stepN-<short-name>`) → PR → squash merge into `main`.
- Before committing, walk the user through each new file and design choice and wait for their go-ahead. Support the user's ownership of core code with explanations, skeletons and reviews.
- Write comments and docstrings in English. Keep reusable logic in `src/sqlagent/`, CLI entry points in `scripts/` and tests in `tests/`. Mark data-dependent tests with `@pytest.mark.data`.
- Put all experiment settings in versioned YAML under `configs/{sft,grpo,eval}/`. Store derived JSONL in `data/processed/` and run artifacts in `outputs/<run_name>/`. Use `evaluate.py` for evaluation code.
- Use the Mac for preprocessing, tests, tokenizer checks and tiny Qwen3-0.6B smoke runs. Plan A40 GPU work for SFT, vLLM evaluation and GRPO. Check pricing, measure a pilot against the $50 target and terminate rented pods after use. Keep full BIRD train and SNAILS SQLite downloads on the GPU machine.

## Local commands

```bash
conda activate schemalink
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest -q -m "not data"
bash scripts/download_data.sh     # optional multi-dataset download
python -m pytest -q -rs            # show any skipped data checks
```
