from slice_sql.model import Reply


def test_repairs_once_and_groups_results_across_sql(db):
    from slice_sql.feedback import choose

    calls = []

    def repair(message):
        calls.append(message)
        return Reply("SELECT name FROM students WHERE id=1")

    items = [Reply("SELECT 'Bob'"), Reply("SELECT bad_name FROM students"), Reply("SELECT 'Alice'")]
    winner, all_items = choose(db, items, repair, "List only first student", "students.name")
    assert winner.outcome.rows == [("Alice",)]
    assert all_items[1].history[0]["status"] == "SCHEMA"
    assert "bad_name" in calls[0] and "name" in calls[0]
    assert len(calls) == 1 and winner.votes == 2


def test_empty_retained_and_repairs_bounded(db):
    from slice_sql.feedback import choose

    bad = Reply("SELECT bad FROM students")
    win, items = choose(db, [Reply("SELECT 1 WHERE 0"), bad], lambda _: bad, "Who?", "")
    assert win.outcome.status == "EMPTY"
    assert len(items[1].history) == 3


def test_dedup_preserves_literals_and_order(db):
    from slice_sql.feedback import choose

    replies = [
        Reply("SELECT 'a'"),
        Reply("select 'a'"),
        Reply("SELECT 'A'"),
        Reply("SELECT 'A' AS name"),
    ]
    win, items = choose(db, replies, None, "", "")
    assert len(items) == 3 and win.outcome.rows == [("A",)]
    win, items = choose(
        db,
        [
            Reply("SELECT id FROM students ORDER BY id DESC"),
            Reply("SELECT id FROM students ORDER BY id"),
        ],
        None,
        "",
        "",
    )
    assert win.votes == 1


def test_no_survivor_exposes_failure(db):
    from slice_sql.feedback import choose

    win, _ = choose(db, [Reply("DROP TABLE students")], None, "", "")
    assert win.outcome.status == "SYNTAX" and win.votes == 0
