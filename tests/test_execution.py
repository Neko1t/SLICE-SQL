import pytest


@pytest.mark.parametrize(
    ("sql", "status"),
    [
        ("SELECT name FROM students", "OK"),
        ("WITH c AS (select * from courses) SELECT * FROM c", "OK"),
        ("SELECT count(*) FROM students WHERE 0", "OK"),
        ("SELECT * FROM students WHERE 0", "EMPTY"),
        ("SELECT NULL", "EMPTY"),
        ("SELECT nothing_here FROM students", "SCHEMA"),
        ("SELECT * FROM missing", "SCHEMA"),
        ("SELECT (", "SYNTAX"),
        ("DROP TABLE students", "SYNTAX"),
        ("SELECT 1; DELETE FROM students", "SYNTAX"),
        ("PRAGMA writable_schema=ON", "SYNTAX"),
        ("SELECT load_extension('x')", "SYNTAX"),
    ],
)
def test_sql_states_and_readonly(db, sql, status):
    from slice_sql.execution import execute

    assert execute(db, sql).status == status
    assert execute(db, "select count(*) from students").rows == [(3,)]


def test_limits_prevent_partial_voting(db):
    from slice_sql.execution import execute

    assert execute(db, "select name from students", limit=2).status == "LIMIT"
    sql = "WITH RECURSIVE n(x) AS (VALUES (1) UNION ALL SELECT x+1 FROM n) SELECT max(x) FROM n"
    assert execute(db, sql, timeout=0.05).status == "TIMEOUT"
