from pathlib import Path

import pytest


def test_misaligned_exports_rejected(tmp_path):
    from slice_sql.official import pairs

    (tmp_path / "predictions.json").write_text('[{"db_id":"a","sql":"SELECT 1","index":0}]')
    (tmp_path / "gold.sql").write_text("SELECT 1\tb\n")
    with pytest.raises(ValueError):
        list(pairs(tmp_path, "spider", Path(".")))


def test_modified_external_tool_rejected(tmp_path):
    from slice_sql.official import load_tool

    (tmp_path / "parse.py").write_text("raise RuntimeError('must not run')")
    with pytest.raises(ValueError):
        load_tool(tmp_path, "parse.py", False)


def test_bird_ex_only_skips_timing_and_keeps_existing_ves(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from slice_sql import official

    (tmp_path / "manifest.json").write_text('{"dataset":"bird","ids":[5,9]}')
    (tmp_path / "upstream.json").write_text('{"iterations":100}')
    rows = [(i, "db", "SELECT 1", "SELECT 1") for i in (5, 9)]
    monkeypatch.setattr(official, "pairs", lambda *args: rows)

    def load(folder, filename, fetch):
        assert filename == "evaluation.py"
        return SimpleNamespace(execute_model=lambda pred, gold, db, i, timeout: {"res": int(i == 5)})

    monkeypatch.setattr(official, "load_tool", load)
    report = official.score(tmp_path, tmp_path, ex_only=True)
    assert report["ex"] == 0.5 and report["iterations"] == 0 and report["ves_percent"] is None
    assert report["cases"] == [{"index": 5, "match": 1}, {"index": 9, "match": 0}]
    assert (tmp_path / "upstream_ex.json").exists()
    assert (tmp_path / "upstream.json").read_text() == '{"iterations":100}'


def test_parallel_bird_keeps_input_order_and_tracks_failed_timings(tmp_path, monkeypatch):
    import json
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    from slice_sql import official

    ids = list(range(19, 0, -1))
    rows = [(i, "db", "SELECT 1", "SELECT 1") for i in ids]
    (tmp_path / "manifest.json").write_text(json.dumps({"dataset": "bird", "ids": ids}))
    monkeypatch.setattr(official, "pairs", lambda *args: rows)
    monkeypatch.setattr(official, "ProcessPoolExecutor", ThreadPoolExecutor)

    def load(folder, filename, fetch):
        if "ves" in filename:
            return SimpleNamespace(execute_model=lambda *a: {"time_ratio": int(a[3] != 11)})
        return SimpleNamespace(execute_model=lambda *a: {"res": int(a[3] != 13)})

    monkeypatch.setattr(official, "load_tool", load)
    serial = official.score(tmp_path, tmp_path)
    report = official.score(tmp_path, tmp_path, fetch=True, workers=3)
    assert report == serial | {"workers": 3}
    assert [c["index"] for c in report["cases"]] == ids
    assert report["ves_failed_ids"] == [11] and report["ves_percent"] is None
    with pytest.raises(ValueError):
        official.score(tmp_path, tmp_path, workers=0)


@pytest.mark.parametrize("ratio,expected", [(1.0, 100), (0.0, None)])
def test_bird_uses_high_resolution_timer_and_flags_missing_ves(
    tmp_path, monkeypatch, ratio, expected
):
    from time import perf_counter
    from types import SimpleNamespace

    from slice_sql import official

    (tmp_path / "manifest.json").write_text('{"dataset":"bird","ids":[7]}')
    ex = SimpleNamespace(execute_model=lambda *args: {"res": 1})
    ves = SimpleNamespace()

    def measure(*args):
        assert ves.time.time is perf_counter
        return {"time_ratio": ratio}

    ves.execute_model = measure
    monkeypatch.setattr(official, "pairs", lambda *args: [(7, "db", "SELECT 1", "SELECT 1")])
    monkeypatch.setattr(
        official, "load_tool", lambda root, name, fetch: ves if "ves" in name else ex
    )
    report = official.score(tmp_path, tmp_path)
    assert report["ex"] == 1 and report["ves_percent"] == expected
    assert report["ves_failed_ids"] == ([] if ratio else [7])
    assert report["ves_clock"] == "time.perf_counter"
