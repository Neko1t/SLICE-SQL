import sqlite3

from slice_sql.data import schema
from slice_sql.linking import Linker
from slice_sql.values import Match


def test_keep_explicit_columns_even_beyond_normal_column_budget(db):
    con = sqlite3.connect(db)
    con.execute('ALTER TABLE students ADD COLUMN "Paid Amount (USD)" REAL')
    con.close()
    linker = Linker(db, schema(db), infer=False)
    matches = [Match("students", "gender", "F", "female", 1)]
    slim, _ = linker.select(
        "Show region for female students. fee = `Paid Amount (USD)` / 100",
        matches,
        small=0,
        top_tables=1,
        top_columns=1,
        beta=2,
    )
    assert set(slim.tables["students"]) == {"id", "gender", "region", "Paid Amount (USD)"}
