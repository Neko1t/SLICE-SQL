import json

import pytest

from slice_sql.cli import main
from slice_sql.model import Model, Reply


def save_run(db, tmp_path, monkeypatch):
    dest = tmp_path / "school"
    dest.mkdir()
    (dest / "school.sqlite").write_bytes(db.read_bytes())
    q = tmp_path / "dev.json"
    q.write_text(json.dumps([{"db_id": "school", "question": "Who?", "query": "SELECT 'Alice'"}]))
    train = tmp_path / "train.json"
    train.write_text(json.dumps([{"question": "Other?", "query": "SELECT 0"}]))
    # Entities, draft, 5 generations (one duplicate), repair of the first candidate.
    replies = iter(
        [
            "[]",
            "SELECT 0",
            "SELECT bogus",
            "SELECT 'Bob'",
            "SELECT 'Bob' AS b",
            "SELECT 'Alice'",
            "select 'Alice'",
            "SELECT name FROM students WHERE id=1",
        ]
    )
    monkeypatch.setattr(Model, "ask", lambda *a, **kw: Reply(next(replies), 8, 2))
    out = tmp_path / "full"
    assert (
        main(
            [
                "eval",
                "--questions",
                str(q),
                "--db-root",
                str(tmp_path),
                "--train",
                str(train),
                "--cache",
                str(tmp_path / "cache"),
                "--output",
                str(out),
            ]
        )
        == 0
    )
    return out, q


def test_replay_preserves_first_candidate_repair_and_vote_tie_breaks(db, tmp_path, monkeypatch):
    from slice_sql.replay import replay

    run, questions = save_run(db, tmp_path, monkeypatch)
    report = replay(run, questions, tmp_path)
    row = report["cases"][0]
    assert row["no_c"] is False and row["repair_only"] is True
    assert row["vote_only"] is False and row["full"] is True
    assert row["any_initial"] and row["any_final"]
    assert report["scores"]["repair_only"] == 1
    assert report["effects"]["full_vs_vote_only"]["gains"] == 1
    assert report["scored"] == 1 and report["unscored"] == 0


def test_replay_rejects_changed_questions_and_outcomes(db, tmp_path, monkeypatch):
    from slice_sql.replay import replay

    run, questions = save_run(db, tmp_path, monkeypatch)
    file = run / "traces" / "000000.json"
    trace = json.loads(file.read_text())
    trace["correct"] = False
    file.write_text(json.dumps(trace))
    with pytest.raises(ValueError, match="mismatch"):
        replay(run, questions, tmp_path)
    questions.write_text("[]")
    with pytest.raises(ValueError, match="questions"):
        replay(run, questions, tmp_path)


def test_render_evaluation_checks_every_attempt_without_model(db, tmp_path, monkeypatch):
    from slice_sql.report import evaluation_trace, render

    run, questions = save_run(db, tmp_path, monkeypatch)
    trace = evaluation_trace(run, 0, questions, tmp_path)
    assert trace["rows"] == [("Alice",)]
    html = render(trace)
    assert "Local match" in html and "Different result" in html
    assert "SCHEMA" in html and "Repair 1" in html
    assert "Alice" in html and "Selected #1" in html
    with pytest.raises(ValueError, match="sample"):
        evaluation_trace(run, 1, questions, tmp_path)
