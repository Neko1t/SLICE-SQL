import csv
import json

import pytest


def matrix(root, dataset):
    for name in ("b0", "b1", "full"):
        folder = root / name
        folder.mkdir(parents=True)
        meta = {
            "profile": name,
            "ids": [3, 8],
            "dataset": dataset,
            "model": "test",
            "questions": "mock",
            "databases": {"private path": [3, 4]},
        }
        (folder / "manifest.json").write_text(json.dumps(meta))
        with (folder / "cases.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["index", "db", "correct", "valid", "input_tokens", "output_tokens", "seconds"]
            )
            writer.writerow([3, "private db", name == "full", True, 10, 1, 3.5])
            writer.writerow([8, "private db", name == "b1", True, 15, 2, 4.5])
        (folder / "upstream.json").write_text(
            json.dumps(
                {"dataset": dataset, "cases": [{"index": 3, "match": 1}, {"index": 8, "match": 0}]}
            )
        )
    cases = [
        {
            "index": i,
            "db": "private db",
            "no_c": False,
            "vote_only": False,
            "repair_only": i == 3,
            "full": i == 3,
            "any_initial": False,
            "any_final": i == 3,
        }
        for i in (3, 8)
    ]
    (root / "full" / "replay.json").write_text(json.dumps({"dataset": dataset, "cases": cases}))
    return root


def test_cross_dataset_pairing_export_and_scores(tmp_path):
    from slice_sql.study import collect, summarize, write_scores

    folders = [matrix(tmp_path / n, n) for n in ("spider", "bird")]
    items = collect(folders)
    assert len(items) == 4
    stats = summarize(items)
    assert stats["full_vs_b1"]["gains"] == stats["full_vs_b1"]["losses"] == 2
    assert stats["profiles"]["b0"]["local_ex"] == 0
    assert stats["profiles"]["b0"]["upstream_ex"] == 0.5
    assert stats["profiles"]["full"]["mean_tokens"] == 14
    assert stats["profiles"]["full"]["mean_seconds"] == 4
    assert stats["full_vs_no_c"]["gains"] == 2
    assert stats["missed_final"] == 0
    path = tmp_path / "scores.csv"
    write_scores(path, items)
    assert "private" not in path.read_text()
    assert len(path.read_text().splitlines()) == 5
    with pytest.raises(ValueError, match="Duplicate"):
        collect(folders * 2)


def test_study_requires_the_same_examples_and_complete_upstream_scores(tmp_path):
    from slice_sql.study import collect

    folder = matrix(tmp_path / "one", "bird")
    path = folder / "b1" / "upstream.json"
    path.write_text(json.dumps({"dataset": "bird", "cases": [{"index": 3, "match": 1}]}))
    with pytest.raises(ValueError, match="upstream"):
        collect([folder])
    path = folder / "b1" / "manifest.json"
    meta = json.loads(path.read_text())
    meta["questions"] = "other"
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="manifest"):
        collect([folder])


def test_bird_ex_only_can_be_combined_before_timings_finish(tmp_path):
    from slice_sql.study import collect

    folder = matrix(tmp_path / "bird", "bird")
    expected = collect([folder])
    full = folder / "full"
    (full / "upstream.json").rename(full / "upstream_ex.json")
    assert collect([folder]) == expected


def test_upstream_comparisons_preserve_all_cases_when_local_gold_exceeds_limit(tmp_path):
    from slice_sql.study import collect, summarize

    rows = collect([matrix(tmp_path / "bird", "bird")])
    rows[0].update(b0=None, b1=None, full=None, b0_upstream=0, b1_upstream=0)
    stats = summarize(rows)
    assert stats["total"] == 2 and stats["scored"] == 1
    assert stats["profiles"]["full"]["upstream_ex"] == 0.5
    assert stats["profiles"]["full"]["local_ex"] == 0
    assert stats["upstream_full_vs_b0"]["gains"] == 1
    assert stats["upstream_full_vs_b1"]["paired"] == 2
