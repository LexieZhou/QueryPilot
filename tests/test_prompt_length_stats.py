import importlib.util
from collections import Counter
from pathlib import Path

from sqlagent.schema import Column, Schema, Table

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/prompt_length_stats.py"
spec = importlib.util.spec_from_file_location("prompt_length_stats", SCRIPT)
stats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)


class CharTokenizer:
    """One token per character, enough to exercise the report without a model."""

    def encode(self, text, add_special_tokens=False):
        return list(text)


def test_schema_report_skips_questions_for_unknown_databases(capsys):
    schemas = {"shop": Schema("shop", [Table("Orders", [Column("id")])])}
    counts = Counter({"shop": 3, "gone": 2, "lost": 1})
    stats.schema_report(CharTokenizer(), "toy", schemas, counts, top=1)
    out = capsys.readouterr().out
    assert "skipped 3 examples from 2 databases missing from the tables file: gone, lost" in out
    assert "  3 examples" in out and "per example" in out


def test_schema_report_with_no_known_databases_omits_per_example_stats(capsys):
    schemas = {"shop": Schema("shop", [Table("Orders", [Column("id")])])}
    stats.schema_report(CharTokenizer(), "toy", schemas, Counter({"gone": 2}), top=0)
    out = capsys.readouterr().out
    assert "skipped 2 examples" in out and "per example" not in out
