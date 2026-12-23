import json
from pathlib import Path

import pytest

from sqlagent.spider import prepare_spider, split_databases

ROOT = Path(__file__).resolve().parents[1]
SPIDER = ROOT / "data/raw/spider/spider_data"


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def raw(tmp_path):
    schemas = []
    for db in ("a", "b", "c"):
        schemas.append({
            "db_id": db,
            "table_names_original": ["People", "Orders"],
            "column_names_original": [[-1, "*"], [0, "ID"], [0, "Name"], [1, "Person_ID"]],
            "column_types": ["text", "number", "text", "number"],
            "primary_keys": [1],
            "foreign_keys": [[3, 1]],
        })
        db_dir = tmp_path / "database" / db
        db_dir.mkdir(parents=True)
        (db_dir / f"{db}.sqlite").touch()
    queries = [
        ("a", "SELECT p.name FROM people p JOIN orders o ON p.id = o.person_id"),
        ("b", "SELECT COUNT(*) FROM PEOPLE"),
        ("a", "SELECT Name, fake FROM People"),
        ("c", "SELECT * FROM Orders"),
        ("b", "DROP TABLE People"),
    ]
    examples = [{"db_id": db, "question": f"问题 {i}", "query": sql}
                for i, (db, sql) in enumerate(queries)]
    (tmp_path / "tables.json").write_text(json.dumps(schemas))
    (tmp_path / "train_spider.json").write_text(json.dumps(examples))
    (tmp_path / "dev.json").write_text('[{"db_id": "held_out"}]')
    (tmp_path / "train_others.json").write_text('[{"db_id": "ignore"}]')
    return tmp_path


def test_split_by_database():
    ids = {f"db{i}" for i in range(140)}
    split = split_databases(ids, 42, 0.1)
    assert len(split["val"]) == 14
    assert set(split["train"]).isdisjoint(split["val"])
    assert set(split["train"]) | set(split["val"]) == ids
    assert split == split_databases(ids, 42, 0.1)
    assert split != split_databases(ids, 43, 0.1)
    assert len(split_databases({"a", "b"}, 42, 0.1)["val"]) == 1
    with pytest.raises(ValueError):
        split_databases({"a"}, 42, 0.1)
    for fraction in (0, 1, -0.1, float("nan")):
        with pytest.raises(ValueError):
            split_databases(ids, 42, fraction)


def test_labels_and_exclusions(raw):
    out = raw / "out"
    manifest = prepare_spider(raw, out, seed=7)
    assert manifest == json.loads((out / "split_manifest.json").read_text())
    assert manifest["seed"] == 7
    assert manifest["input_count"] == 5
    assert manifest["kept"] == {"train": 2, "val": 1}
    assert manifest["excluded"] == {"parse_error": 1, "unresolved": 1}
    rows = []
    for split in ("train", "val"):
        for row in read_rows(out / f"spider_{split}.jsonl"):
            assert row["split"] == split
            assert row["db_id"] in manifest["db_ids"][split]
            assert row["source"] == "spider"
            assert Path(row["db_path"]).is_file()
            rows.append(row)
    by_id = {row["example_id"]: row for row in rows}
    assert by_id["spider:train_spider:0"]["schema_links"] == {
        "People": ["ID", "Name"], "Orders": ["Person_ID"]
    }
    assert by_id["spider:train_spider:0"]["join_keys"] == {
        "People": ["ID"], "Orders": ["Person_ID"]
    }
    assert sum(manifest["with_join_keys"].values()) == 1
    assert by_id["spider:train_spider:1"]["join_keys"] == {}
    assert by_id["spider:train_spider:1"]["schema_links"] == {"People": []}
    assert by_id["spider:train_spider:3"]["schema_links"] == {"Orders": []}
    unresolved, invalid = read_rows(out / "spider_excluded.jsonl")
    assert unresolved["links"]["unresolved"] == ["?.fake"]
    assert invalid["error"]
    assert "schema_links" not in unresolved and "schema_links" not in invalid
    assert unresolved["split"] == by_id["spider:train_spider:0"]["split"]
    assert invalid["split"] == by_id["spider:train_spider:1"]["split"]

    original = {p.name: p.read_bytes() for p in out.iterdir()}
    prepare_spider(raw, out, seed=7)
    assert original == {p.name: p.read_bytes() for p in out.iterdir()}


def test_dev_overlap_rejected_before_writing(raw):
    (raw / "dev.json").write_text('[{"db_id": "a"}]')
    with pytest.raises(ValueError, match="overlaps Spider dev"):
        prepare_spider(raw, raw / "out")
    assert not (raw / "out").exists()


def test_reseeding_preserves_ids_and_labels(raw):
    out = raw / "out"

    def build(seed):
        prepare_spider(raw, out, seed=seed)
        return {
            row["example_id"]: (row["question"], row["gold_sql"], row["schema_links"])
            for split in ("train", "val")
            for row in read_rows(out / f"spider_{split}.jsonl")
        }

    assert build(42) == build(7)


def test_missing_database_does_not_overwrite_previous_output(raw):
    out = raw / "out"
    prepare_spider(raw, out)
    original = {p.name: p.read_bytes() for p in out.iterdir()}
    (raw / "database/a/a.sqlite").unlink()
    with pytest.raises(FileNotFoundError, match="a.sqlite"):
        prepare_spider(raw, out, seed=78)
    assert original == {p.name: p.read_bytes() for p in out.iterdir()}


@pytest.mark.data
def test_spider_source_coverage(tmp_path):
    if not (SPIDER / "train_spider.json").exists():
        pytest.skip("Spider not downloaded")
    source = json.loads((SPIDER / "train_spider.json").read_text())
    manifest = prepare_spider(SPIDER, tmp_path)
    assert manifest["input_count"] == len(source) == 7000
    assert len(manifest["db_ids"]["val"]) == 14
    seen = set()
    for name in ("train", "val", "excluded"):
        rows = read_rows(tmp_path / f"spider_{name}.jsonl")
        if name != "excluded":
            assert len(rows) == manifest["kept"][name] > 0
            assert sum(bool(row["join_keys"]) for row in rows) == manifest["with_join_keys"][name] > 0
        for row in rows:
            if name != "excluded":
                assert row["split"] == name
                assert row["schema_links"]
                for table, keys in row["join_keys"].items():
                    assert keys and set(keys) <= set(row["schema_links"][table])
                assert not Path(row["db_path"]).is_absolute()
            index = int(row["example_id"].split(":")[-1])
            assert index not in seen
            seen.add(index)
            assert row["db_id"] == source[index]["db_id"]
            assert row["db_id"] in manifest["db_ids"][row["split"]]
            assert row["question"] == source[index]["question"]
            assert row["gold_sql"] == source[index]["query"]
            assert (ROOT / row["db_path"]).is_file()
    assert seen == set(range(len(source)))
