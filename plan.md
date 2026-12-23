# QueryPilot — End-to-end text-to-SQL agent

**Status · Week 1 in progress.** This is a four-week implementation plan. The weeks are relative milestones. Checkboxes track verified work, and experiment settings are starting points until a pilot measures quality and cost.

## Goal

Build a reproducible system that answers natural-language questions over SQLite and shows how it chose tables, recovered missing information and arrived at an answer. A developer should be able to replay a recorded query and inspect the SQL, result, tool calls, latency and cost.

Three comparisons guide the project.

1. Does a trained schema linker reduce the SQL model's input enough to justify its own latency and cost?
2. When the linker misses a column or join key, how often can an agent recover it with tools?
3. Does GRPO improve execution accuracy over supervised fine-tuning (SFT)? Can a cost-aware reward reduce unnecessary calls while preserving accuracy?

## Architecture

```mermaid
flowchart TD
    Q[Question] --> L[Schema linker]
    S[Full database schema] --> L
    L --> V[Validate selected tables and columns]
    V --> A[SQL agent]
    Q --> A
    D[Table name directory] --> A
    A --> T{Tool call or final SQL?}
    T -->|Inspect, sample or execute| DB[Read-only SQLite tools]
    DB -->|Observations or errors| A
    T -->|Final SQL| X[Execute and return results]
    X --> R[Benchmark and replay trace]
```

Use one Qwen3-1.7B base with two specialized LoRA adapters. Switch adapters between stages so the base weights can stay resident. Use Qwen3-0.6B for small development runs. Start with TRL and PEFT for SFT, vLLM for batched inference and verl for multi-turn GRPO. Verify adapter loading and tool-call formatting in a small run before scaling.

| Stage | Input | Output | Training |
| --- | --- | --- | --- |
| Schema linker | Question and full schema | JSON mapping tables to columns | SFT on labels extracted from reference SQL |
| SQL generator | Question, schema context and table names | SQL | SFT on reference queries with varied schema context |
| SQL agent | Same inputs plus tool history | Tool calls followed by final SQL | Continue the SQL adapter on demonstrations, then GRPO |
| Evaluation and replay | Predictions, observations and timings | Scores, failure categories and replayable traces | No training |

Keep the trained linker fixed when comparing SQL policies. The SQL generator and agent are successive checkpoints of the second adapter. The previous plan used linking quality primarily as a reward. Here, the linker supplies the initial context at inference time.

## Week 1 — Build and evaluate the schema linker

### Existing work

- [x] Add the [data download script](scripts/download_data.sh) and [Qwen3 smoke test](scripts/smoke_zero_shot.py). The smoke test uses a few BIRD dev questions.
- [x] Implement [schema loading and serialization](src/sqlagent/schema.py) from Spider-format JSON and read-only SQLite, including case-insensitive lookups, primary keys and foreign keys.
- [x] Add [schema token statistics](scripts/prompt_length_stats.py) for BIRD, SNAILS Native and Spider. Spider also has complete linker sequence measurements.
- [x] Implement [SQL reference extraction](src/sqlagent/parse_sql.py) with SQLGlot and [tests](tests/test_parse_sql.py) for joins, aliases, nested queries, CTEs, wildcards, ambiguous columns and invalid inputs.

[PR #3](https://github.com/LexieZhou/QueryPilot/pull/3) reported zero parse failures on 7,000 Spider train queries, with one unresolved example. BIRD train metadata left 352 of 9,428 examples with unresolved references. These checks measure parser coverage. No learned linker or SQL benchmark scores are available yet.

### Data and labels

- [x] Build [reproducible train and validation splits](scripts/prepare_spider.py) from Spider `train_spider.json` only. Hold out about 10% of databases for validation. Reserve Spider dev for testing. Save the seed and database lists, and assert disjoint database IDs before creating variants.
- [x] Write JSONL under `data/processed/` with `source`, `split`, `db_id`, `db_path`, `question`, `gold_sql` and `schema_links`. Keep a stable example ID across prompts, predictions and traces.
- [x] Use `extract_links(gold_sql, schema)` to build targets. Group resolved columns by table, preserving original spelling. Keep a referenced table with an empty list for table-only links such as `COUNT(*)`. Log parse failures and unresolved references for review. Never turn an invented name into a positive label.
- [x] Annotate [join keys](src/sqlagent/parse_sql.py) separately from all referenced columns. The default split has 2,511 training and 254 validation examples with annotated keys.
- [x] Implement [JSON validation and per-example scoring](src/sqlagent/evaluate.py) and a [batch evaluator](scripts/evaluate.py). Check perfect, malformed and missing-key predictions on Spider validation.
- [x] Implement [linker prompt formatting](src/sqlagent/prompts.py) and completion-only labels. Check token boundaries against Qwen3's native template and measure untruncated Spider sequences.
- [x] Implement [batched linker inference](scripts/infer_linker.py) and verify automatic scoring against the standalone evaluator. In a local Qwen3-0.6B smoke run, all ten responses on the first ten validation questions (`farm`) included Markdown fences and failed strict JSON validation.
- [ ] Run S0 with Qwen3-1.7B on all 709 Spider validation questions with the compact prompt and save raw predictions, metrics and token counts.
- [x] Implement [S1 LoRA training](scripts/train_linker.py), check all 6,290 training and 709 validation sequences, and reload a two-step Qwen3-0.6B adapter for a ten-question smoke run.
- [ ] Train the Qwen3-1.7B S1 LoRA adapter and compare it with S0 on the same 709 questions.

For “Which customers have orders totaling more than $1,000?”, a target could be

```json
{
  "customers": ["id", "name"],
  "orders": ["customer_id", "amount"]
}
```

The linker sees the question and schema only. At inference, validate its output against the database. Keep valid identifiers and log rejected ones. On malformed JSON, record a failure and pass an empty selection plus the table directory. Apply the same fallback to every predicted-schema run.

### Linker experiments

| ID | Schema shown to the linker | Training | Priority |
| --- | --- | --- | --- |
| S0 | Compact table and column names | Zero-shot | First |
| S1 | Compact table and column names | LoRA SFT | First |
| S2 | Names and types | LoRA SFT | Optional |
| S3 | Names and primary/foreign keys | LoRA SFT | Optional |

The four experiments use the same compact layout. S2 enables `include_types` and S3 enables `include_keys`. The separate DDL serializer `serialize_s2` includes both types and keys and is only a reference for schema-length comparisons.

Use [2,048 tokens](configs/sft/linker.yaml) for the shared training and validation sequence limit. With Qwen3-1.7B and seed 42, the longest S1 training sequence has 591 tokens. The longest validation sequence has 1,161 tokens. A 1,024-token cap would truncate 82 validation examples from `baseball_1`. Recheck lengths when changing prompts, targets or tokenizers.

Report table and column precision, recall and F1, JSON validity, the fraction of predictions with unknown identifiers, and recall of gold join keys on queries with annotated keys. Count invalid outputs as failures. Measure schema compression as `1 - selected_schema_tokens / full_schema_tokens` with the same tokenizer and formatting. Report the table directory and other prompt overhead in actual SQL input tokens.

**Exit check** — Save a reproducible split, validate a sample of generated labels by hand, test perfect and malformed predictions, and record S0 and S1 validation results with the first adapter checkpoint.

## Week 2 — Generate SQL and verify results

- [ ] Implement a read-only SQLite executor and execution accuracy (EX) evaluator. Test aliases, duplicate rows, ordering, timeouts, empty results, write rejection and preview truncation.
- [ ] Validate reference SQL against real databases. Record errors, timeouts and empty reference results with reasons and counts. Exclude these explicitly from the scored set before comparing models. Keep all prediction failures in the denominator.
- [ ] Build the SQL SFT dataset, test completion-only loss masks and train the second LoRA adapter. Run full-schema and predicted-schema inference with the same SQL checkpoint.
- [ ] Run E0–E2 and the oracle control on validation databases. Save model outputs, executed results or comparison records, token counts and timings.

### Vary the schema context

The SQL generator must work with imperfect predictions. Use the following starting mix across SQL and recovery demonstrations. Reserve the last category for tool-enabled training in Week 3. Normalize the first three weights for SQL-only training.

| Context | Target share | Expected behavior |
| --- | ---: | --- |
| Gold tables and columns | 40% | Generate SQL with the required facts present |
| Full schema | 30% | Choose relevant columns amid distractors |
| Gold schema plus irrelevant columns | 20% | Ignore plausible but unnecessary fields |
| Incomplete schema plus tool recovery | 10% | Inspect the table, recover the missing field and then answer |

Generate variants only within the source split. Keep gold links out of ordinary inference. Check the actual proportions and compare training contexts with linker mistakes on validation data.

### Scoring contract

Open databases with `connect_readonly`. Allow a single read-only query, enforce a 5-second timeout and restrict tool previews to 20 rows. Score **complete** results as multisets, preserving duplicate counts. Respect row order when the reference has an outer `ORDER BY`. A successful execution with incorrect rows earns zero.

**Exit check** — Reference SQL scored against itself achieves EX = 1.0 on the eligible set. A query differing only after the first 20 rows fails the comparison. A question can pass through both adapters to a verified SQLite result.

## Week 3 — Teach recovery and compare GRPO rewards

- [ ] Implement the tool environment, conversation loop and scripted recovery demonstrations. Include missing join keys, wrong columns, execution errors and cases needing no tools.
- [ ] Continue the SQL adapter on agent demonstrations. Verify loss masks after chat formatting, then run E3 and save the starting checkpoint for both GRPO variants.
- [ ] Pilot GRPO for 20–30 optimizer steps. Inspect correctness, tool counts, within-group reward variation, memory, throughput and projected spend before scaling.
- [ ] Run E4 and E5 from the same E3 checkpoint with matched questions, rollout settings and fixed linker predictions. Record training curves and validation results.

### Tool contract

The agent starts with the question, predicted schema and all table names. Use Qwen3 native tool-call JSON with thinking disabled. Allow **five tool calls total**, including failed calls. After the fifth observation, allow a final SQL response only. A malformed trajectory, excess calls or missing final SQL earns zero. The evaluator's final execution does not count as a model-requested call.

| Tool | Observation |
| --- | --- |
| `get_schema(table_name)` | Columns, types, primary keys and foreign keys for one table |
| `sample_rows(table_name, limit=3)` | A small sample with bounded values and a maximum of five rows |
| `execute_sql(query)` | Read-only result preview or an error the model can use to revise the query |

Bound each tool response to about 1,000 tokens. Mask prompts and tool observations in both SFT and GRPO. Compute loss only on model-generated tokens. Test a full conversation token by token after any chat-template change.

### Rewards and starting settings

Let `C` equal 1 for a valid final query whose execution matches the reference and 0 otherwise. Let `N` be the number of model-requested tool calls. Assign reward at the end of the episode.

| Variant | Reward | What it tests |
| --- | --- | --- |
| E4 · Correctness | `C` | Can RL improve execution accuracy? |
| E5 · Cost-aware | `C * (1 - 0.05 * N)` | Among correct solutions, can the agent learn to use fewer calls? |

An incorrect answer earns zero under both objectives. Track all-wrong groups and groups with identical rewards. Compare actual EX and calls alongside mean reward. A policy that stops trying may use fewer tools while answering fewer questions correctly.

| Setting | Starting value |
| --- | --- |
| Base and LoRA | Qwen3-1.7B, rank 16, alpha 32 |
| SFT / GRPO learning rates | `1e-4` / `5e-6` |
| GRPO training subset | 200–500 questions from training databases |
| Rollouts per question | 4 |
| Maximum completion length | 1,024 generated tokens |
| Maximum tool calls | 5 |

If resources remain, test an unconditional penalty `C - 0.05 * N` or revisit the earlier linking reward as a separate ablation. Neither is required for the main comparison.

**Exit check** — Replay at least one real recovery trace and one failure. Verify call counting and reward values with unit tests. Record which GRPO runs completed and the cost of each.

## Week 4 — Benchmark and demonstrate the system

### Benchmark

Use the same eligible questions, greedy decoding and execution rules for every row. E0 and E1 get the full schema. E2 and the oracle share E1's SQL checkpoint. E3 adds tool demonstrations and access to tools, so its comparison with E2 measures their combined effect.

| ID | SQL policy | Schema context | Tools | GRPO |
| --- | --- | --- | --- | --- |
| E0 | Base Qwen3-1.7B | Full | No | None |
| E1 | SQL SFT | Full | No | None |
| E2 | SQL SFT | Predicted | No | None |
| E3 | SFT agent | Predicted | Yes | None |
| E4 | Agent initialized from E3 | Predicted | Yes | Correctness |
| E5 | Agent initialized from E3 | Predicted | Yes | Cost-aware |
| Oracle | Same SQL SFT as E2 | Gold | No | None |

The oracle requires no extra training. Its gap from E2 estimates the impact of linker errors. Use the same table directory for both. Record recovery rates on examples missing required columns, and distinguish successful repairs from extra calls that did not change the result.

- [ ] Freeze settings on validation data. Run the benchmark on Spider dev. Use SNAILS Native and Least as a paired, test-only generalization check with SQLite gold queries. Never train, tune or select checkpoints on SNAILS. BIRD is an optional extension. Drop its `evidence` and use real SQLite schemas for BIRD train labels.
- [ ] Report EX, SQL input tokens, total input and generated tokens, calls, latency and cost per question. Include linker inference, adapter switching, retries, tool output and execution in end-to-end measurements. Time actual runs separately from cached-link comparisons.
- [ ] Group results by schema size and naming difficulty. Compare paired accuracy differences with bootstrap confidence intervals where feasible. Inspect failures including invalid JSON, invented identifiers, missing join keys, bad SQL logic and unsuccessful recovery.
- [ ] Build a Streamlit replay demo from real, shareable traces. Show the full schema with selected fields highlighted, linker JSON and compression, tool calls and corrections, then final SQL, rows and measured performance. Label recorded runs and allow replay without a GPU.
- [ ] Publish a README results table and reproducible run references. Include negative results and limitations. Keep private data, course material, adapters and checkpoints out of the public repository.

**Exit check** — A reviewer can trace each published number to a run, replay a query without GPU access and see when schema selection improves or hurts end-to-end performance.

## Compute and scope

The **$50 GPU budget is a target**. Measure pilot cost before committing to larger runs. Use the Mac for data processing, tests and small smoke runs. Rent an A40 for training and batched evaluation as needed. Confirm current pricing and terminate pods after use.

| Stage | Target |
| --- | ---: |
| Linker SFT | $7 |
| SQL SFT and recovery demonstrations | $7 |
| Baselines | $5 |
| GRPO | $20 |
| Final evaluation | $7 |
| Reserve | $4 |
| **Total** | **$50** |

If the pilot exceeds budget, reduce optional schema variants, secondary datasets and reward comparisons first. Preserve both SFT adapters, tool recovery, at least one real GRPO run, end-to-end evaluation and a replayable example. Report omitted comparisons explicitly.

Keep experiment settings in `configs/sft/`, `configs/grpo/` and `configs/eval/`. Save split manifests, model and adapter revisions, seeds, hardware, predictions, timings and traces under `outputs/<run_name>/`. Use W&B or local logs to connect results to runs. See [CLAUDE.md](CLAUDE.md) for development and data-handling rules.
