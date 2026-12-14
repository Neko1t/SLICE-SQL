import pytest

from slice_sql.data import schema


def test_alias_columns_and_literals_are_compared(db):
    from slice_sql.metrics import retrieval_scores

    sql = "SELECT s.name FROM students AS s JOIN enrollment e ON s.id=e.student_id WHERE s.region='HK'"
    trace = {"schema": {"students": ["id", "name", "region"]}, "matches": [{"value": "HK"}]}
    result = retrieval_scores(trace, sql, schema(db))
    assert result["column_recall"] == 0.75
    assert result["table_recall"] == 0.5
    assert result["column_precision"] == 1
    assert result["value_hit"] == 1


def test_paired_intervals_and_discordance():
    from slice_sql.metrics import paired

    x = paired([False] * 6, [True] * 6)
    assert x["difference"] == 1 and x["ci95"] == [1, 1]
    assert x["pvalue"] == pytest.approx(0.03125)
    assert paired([True], [True])["pvalue"] == 1
    with pytest.raises(ValueError):
        paired([True], [])
