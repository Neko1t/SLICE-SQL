import sqlite3

from slice_sql.data import schema


def test_bridge_and_ablation(db):
    from slice_sql.linking import Linker
    from slice_sql.values import Match

    s = schema(db)
    linker = Linker(db, s, infer=False)
    matches = [
        Match("students", "region", "HK", "hong kong", 1),
        Match("courses", "course_name", "AI", "AI", 1),
    ]
    slim, joins = linker.select("region course name", matches, top_tables=2, top_columns=1, small=0)
    assert set(slim.tables) == {"students", "courses", "enrollment"}
    assert "id" in slim.tables["students"] and "gender" not in slim.tables["students"]
    assert len(joins) == 2
    no_path, j = linker.select("region course name", matches, top_tables=2, small=0, paths=False)
    assert "enrollment" not in no_path.tables and not j
    assert linker.select("anything", [])[0].tables == s.tables
    assert linker.select("zzzzz", [], small=0, top_tables=1)[0].tables == s.tables


def test_infers_missing_key_and_honors_switch(db):
    from slice_sql.linking import Linker

    con = sqlite3.connect(db)
    con.executescript(
        "create table fees(student_id integer, amount real);insert into fees values(1,20);"
    )
    con.close()
    s = schema(db)
    assert ("fees", "student_id", "students", "id") in Linker(db, s).inferred
    assert not Linker(db, s, infer=False).inferred


def test_dense_encoder_can_select_without_literal_overlap(db):
    import numpy as np

    from slice_sql.linking import Linker

    def encode(texts):
        return np.array(
            [[1.0, 0.0] if "location" in text or "region" in text else [0.0, 1.0] for text in texts]
        )

    slim, _ = Linker(db, schema(db), encoder=encode, infer=False).select(
        "location", [], small=0, top_tables=1, top_columns=1
    )
    assert set(slim.tables["students"]) == {"region", "id"}
