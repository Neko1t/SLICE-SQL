import json
import sqlite3
from contextlib import closing
from threading import Barrier, Event, Lock

import pytest

from slice_sql.cli import main
from slice_sql.model import Model, Reply


def test_candidate_requests_overlap_but_keep_seeds_order_and_first_tie_break(tmp_path, monkeypatch):
    gate = Barrier(2, timeout=5)
    second = Event()
    lock = Lock()
    active = peak = 0
    finished = []

    def respond(self, prompt, *, temperature, seed):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        gate.wait()
        if seed == 42:
            assert second.wait(5)
        with lock:
            finished.append(seed)
            active -= 1
        if seed == 43:
            second.set()
        return Reply(f"SELECT {seed}", 4, 2)

    monkeypatch.setattr(Model, "ask", respond)
    out = tmp_path / "trace.json"
    assert (
        main(
            [
                "--profile",
                "b0",
                "--candidates",
                "4",
                "--max-inflight",
                "2",
                "--cache",
                str(tmp_path),
                "--output",
                str(out),
            ]
        )
        == 0
    )
    trace = json.loads(out.read_text(encoding="utf8"))
    assert peak == 2 and finished[0] == 43
    assert [c["seed"] for c in trace["calls"]] == [42, 43, 44, 45]
    assert [c["temperature"] for c in trace["calls"]] == [0, 0.7, 0.7, 0.7]
    assert [c["sql"] for c in trace["candidates"]] == [f"SELECT {i}" for i in range(42, 46)]
    assert trace["winner"] == 0 and trace["sql"] == "SELECT 42"
    assert trace["input_tokens"] == 16 and trace["output_tokens"] == 8


@pytest.mark.parametrize("option", ["--workers", "--max-inflight"])
def test_reject_nonpositive_limit(option):
    with pytest.raises(SystemExit):
        main(["eval", option, "0"])


@pytest.fixture
def benchmark(tmp_path):
    rows = []
    for table, name in (("zoo", "Panda"), ("park", "River")):
        place = tmp_path / table
        place.mkdir()
        with closing(sqlite3.connect(place / f"{table}.sqlite")) as db:
            db.executescript(
                f"CREATE TABLE {table}(name TEXT); INSERT INTO {table} VALUES('{name}');"
            )
        sql = f"SELECT name FROM {table}"
        rows.append({"db_id": table, "query": sql, "SQL": sql, "question": f"Find {name}"})
    (tmp_path / "dev.json").write_text(json.dumps(rows))
    (tmp_path / "train.json").write_text(json.dumps([{"question": "One?", "query": "SELECT 1"}]))
    return [
        "--questions",
        str(tmp_path / "dev.json"),
        "--train",
        str(tmp_path / "train.json"),
        "--db-root",
        str(tmp_path),
        "--cache",
        str(tmp_path / "cache"),
        "--output",
        str(tmp_path / "out"),
        "--workers",
        "2",
    ]


@pytest.mark.parametrize("dataset", ["spider", "bird"])
def test_simultaneous_databases_keep_own_schema_matches_and_export_order(
    benchmark, tmp_path, monkeypatch, dataset
):
    both = Barrier(2, timeout=5)

    def respond(self, prompt, **kwargs):
        table, name = ("zoo", "Panda") if "Find Panda" in prompt else ("park", "River")
        if prompt.startswith("List potential"):
            both.wait()
            return Reply(json.dumps([name]))
        assert f'CREATE TABLE "{table}"' in prompt
        return Reply(f"SELECT name FROM {table}")

    monkeypatch.setattr(Model, "ask", respond)
    assert main(["matrix", "--profiles", "b0", "b1", "full", "--dataset", dataset, *benchmark]) == 0
    out = tmp_path / "out" / "full"
    for index, table in enumerate(("zoo", "park")):
        trace = json.loads((out / "traces" / f"{index:06}.json").read_text())
        assert trace["correct"] and trace["retrieval"]["table_recall"] == 1
        assert {m["table"] for m in trace["matches"]} == {table}
        assert [c["stage"] for c in trace["calls"]] == ["entities", "draft"] + ["generate"] * 5
    assert json.loads((out / "run_timing.json").read_text())["max_inflight"] == 2
    if dataset == "spider":
        assert (out / "pred.sql").read_text().splitlines() == [
            "SELECT name FROM zoo",
            "SELECT name FROM park",
        ]
    else:
        assert json.loads((out / "predict_dev.json").read_text()) == {
            "0": "SELECT name FROM zoo\t----- bird -----\tzoo",
            "1": "SELECT name FROM park\t----- bird -----\tpark",
        }


def test_failed_worker_preserves_siblings_and_only_missing_cases_resume(
    benchmark, tmp_path, monkeypatch
):
    both = Barrier(2, timeout=5)

    def interrupted(self, prompt, **kwargs):
        both.wait()
        if "Find Panda" in prompt:
            raise ValueError("model failed")
        return Reply("SELECT name FROM park")

    monkeypatch.setattr(Model, "ask", interrupted)
    argv = ["eval", "--profile", "b0", *benchmark]
    with pytest.raises(SystemExit):
        main(argv)
    out = tmp_path / "out"
    assert (out / "traces" / "000001.json").is_file()
    assert not (out / "metrics.json").exists()
    assert not (out / "traces" / "000000.json").exists()

    def retry(self, prompt, **kwargs):
        assert "Find Panda" in prompt
        return Reply("SELECT name FROM zoo")

    monkeypatch.setattr(Model, "ask", retry)
    assert main(argv) == 0
    timing = json.loads((out / "run_timing.json").read_text())
    assert timing["resumed"] == timing["new_cases"] == 1
    assert timing["wall_seconds"] > 0 and timing["cases_per_second"] > 0
    assert json.loads((out / "metrics.json").read_text())["local_ex"] == 1
    with pytest.raises(SystemExit):
        main([*argv, "--max-inflight", "1"])


def test_one_global_slot_can_serve_multiple_questions_and_repairs(benchmark, tmp_path, monkeypatch):
    observed = set()

    def respond(self, prompt, **kwargs):
        from threading import get_ident

        observed.add(get_ident())
        if prompt.startswith("List potential"):
            return Reply("[]")
        if "Previous SQL:" in prompt:
            return Reply("SELECT 1")
        return Reply("SELECT missing")

    monkeypatch.setattr(Model, "ask", respond)
    assert main(["eval", *benchmark, "--max-inflight", "1"]) == 0
    assert len(observed) == 1
    trace = json.loads((tmp_path / "out" / "traces" / "000000.json").read_text())
    assert trace["calls"][-1]["stage"] == "repair" and trace["status"] == "OK"
