import json

from slice_sql.cli import main
from slice_sql.model import Model, Reply


def test_matrix_compares_aligned_runs_without_loading_another_server(tmp_path, db, monkeypatch):
    folder = tmp_path / "school"
    folder.mkdir()
    (folder / "school.sqlite").write_bytes(db.read_bytes())
    q = tmp_path / "dev.json"
    q.write_text(json.dumps([{"db_id": "school", "query": "SELECT 1", "question": "one?"}]))
    t = tmp_path / "train.json"
    t.write_text(json.dumps([{"query": "SELECT 2", "question": "two?"}]))
    monkeypatch.setattr(Model, "ask", lambda self, msg, **kw: Reply("SELECT 1", 8, 2))
    dest = tmp_path / "matrix"
    assert (
        main(
            [
                "matrix",
                "--profiles",
                "b0",
                "b1",
                "no_c",
                "--questions",
                str(q),
                "--db-root",
                str(tmp_path),
                "--train",
                str(t),
                "--output",
                str(dest),
            ]
        )
        == 0
    )
    assert len(json.loads((dest / "comparison.json").read_text())) == 3
    assert (dest / "no_c" / "cases.csv").exists()
    assert (dest / "comparison.csv").exists()
