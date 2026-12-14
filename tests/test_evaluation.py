import json

import pytest

from slice_sql.model import Model, Reply


@pytest.mark.parametrize("dataset", ["bird", "spider"])
def test_cli_resume_export_and_metrics(db, tmp_path, monkeypatch, dataset):
    from slice_sql.cli import main

    dest = tmp_path / "school"
    dest.mkdir()
    (dest / "school.sqlite").write_bytes(db.read_bytes())
    path = tmp_path / "dev.json"
    path.write_text(
        json.dumps(
            [
                {
                    "question": "Total?",
                    "db_id": "school",
                    "difficulty": "simple",
                    "SQL": "select count(*) from students",
                    "query": "select count(*) from students",
                },
                {"question": "One?", "db_id": "school", "query": "SELECT 1", "SQL": "SELECT 1"},
            ]
        )
    )
    out = tmp_path / "output"

    def respond(self, prompt, **kw):
        assert "select count(*)" not in prompt
        return Reply("SELECT 3", 6, 2)

    monkeypatch.setattr(Model, "ask", respond)
    argv = [
        "eval",
        "--dataset",
        dataset,
        "--profile",
        "b0",
        "--db-root",
        str(tmp_path),
        "--questions",
        str(path),
        "--output",
        str(out),
    ]
    assert main(argv) == 0
    from slice_sql.metrics import compare

    assert compare([out, out])[1]["difference"] == 0
    summary = json.loads((out / "metrics.json").read_text())
    assert summary["local_ex"] == 0.5
    assert summary["valid_rate"] == 1 and summary["mean_tokens"] == 8
    assert summary["total"] == 2 and summary["unscored"] == 0
    if dataset == "bird":
        assert (
            json.loads((out / "predict_dev.json").read_text())["0"]
            == "SELECT 3\t----- bird -----\tschool"
        )
    else:
        assert (out / "pred.sql").read_text().splitlines() == ["SELECT 3", "SELECT 3"]

    def no_repeat(*args, **kwargs):
        pytest.fail("repeated model call")

    monkeypatch.setattr(Model, "ask", no_repeat)
    assert main(argv) == 0
    with pytest.raises(SystemExit):
        main(argv + ["--seed", "83"])


def test_order_duplicates_and_nulls():
    from slice_sql.evaluation import equal

    assert equal([(1,), (2,)], [(2,), (1,)], False, "spider")
    assert not equal([(1,), (2,)], [(2,), (1,)], True, "spider")
    assert not equal([(1,), (1,)], [(1,)], False, "spider")
    assert not equal([(None,)], [], False, "spider")
    assert equal([(1,), (1,)], [(1,)], False, "bird")
