import json

import pytest


def test_read_datasets_without_leaking_answers(db):
    from slice_sql.data import load_cases

    for dataset, key in [("spider", "query"), ("bird", "SQL")]:
        root = db.parent / dataset
        dest = root / "school"
        dest.mkdir(parents=True)
        (dest / "school.sqlite").write_bytes(db.read_bytes())
        file = root / "dev.json"
        file.write_text(
            json.dumps(
                [{"db_id": "school", "question": "Who?", "evidence": "rule", key: "SELECT 123"}]
            )
        )
        (case,) = load_cases(file, root, dataset)
        assert case.gold == "SELECT 123"
        assert case.task.db.exists()
        assert case.task.evidence == ("rule" if dataset == "bird" else "")
        assert "123" not in repr(case.task)


def test_schema_reads_foreign_keys_and_descriptions(db):
    import sqlite3
    from contextlib import closing

    from slice_sql.data import connect, schema

    folder = db.parent / "database_description"
    folder.mkdir()
    (folder / "students.csv").write_text(
        "original_column_name,column_description\nregion,Home territory\n"
    )
    s = schema(db)
    assert ("enrollment", "course_id", "courses", "id") in s.edges
    assert s.tables["students"]["id"].pk
    assert s.tables["students"]["region"].description == "Home territory"
    with closing(connect(db)) as conn, pytest.raises(sqlite3.OperationalError):
        conn.execute("delete from students")
