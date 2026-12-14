import sqlite3

from slice_sql.data import schema


def test_index_real_values_abbreviations_and_reload(db, tmp_path):
    from slice_sql.values import ValueIndex

    index = ValueIndex(db, schema(db), tmp_path / "cache")
    hits = index.search("How many female students from Hong Kong study Artificial Intelligence?")
    actual = {(x.table, x.column, x.value) for x in hits}
    assert ("students", "region", "HK") in actual
    assert ("students", "gender", "F") in actual
    assert ("courses", "course_name", "Artificial Intelligence") in actual
    assert ("students", "gender", "M") not in actual
    assert not index.reused
    assert ValueIndex(db, schema(db), tmp_path / "cache").reused
    conn = sqlite3.connect(db)
    conn.execute("INSERT INTO students VALUES (4,'Anna','F','AU')")
    conn.commit()
    conn.close()
    new = ValueIndex(db, schema(db), tmp_path / "cache")
    assert not new.reused
    assert "Anna" in [h.value for h in new.search("Find 'Anna'")]


def test_fuzzy_and_empty_input(db, tmp_path):
    from slice_sql.values import ValueIndex

    index = ValueIndex(db, schema(db), tmp_path / "cache")
    assert index.search("?!") == []
    assert "Database Systems" in [h.value for h in index.search("Database Systemz")]
    assert len(index.search("Alice Bob Carol", max_per_column=1)) == 1
