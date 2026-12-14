from slice_sql.data import Task, schema


def test_prompt_quotes_and_keeps_evidence(db):
    from slice_sql.generation import prompt

    p = prompt(Task(db, "How many?", "Use count distinct"), schema(db))
    assert 'CREATE TABLE "students"' in p
    assert 'REFERENCES "courses"' in p
    assert "How many?" in p and "Use count distinct" in p


def test_skeleton_reranks_masked_training_examples(tmp_path):
    import json

    from slice_sql.generation import ExamplePool, skeleton

    rows = [
        {"question": "How many records?", "query": "SELECT name FROM pets"},
        {"question": "How many records?", "query": "SELECT COUNT(*) FROM pets"},
        {"question": "What is the sum?", "query": "SELECT SUM(id) FROM pets"},
    ]
    train = tmp_path / "train.json"
    train.write_text(json.dumps(rows))
    pool = ExamplePool.load(train)
    assert skeleton("SELECT a FROM b WHERE c=2") == skeleton("select xx from yy where d=7")
    matches = pool.rank("How many records?", ["students"], "SELECT COUNT(*) FROM students")
    assert matches[0].sql == "SELECT COUNT(*) FROM pets"
    assert len(set(matches)) == 3


def test_example_pool_rejects_dev(tmp_path):
    import pytest

    from slice_sql.generation import ExamplePool

    path = tmp_path / "dev.json"
    path.write_text("[]")
    with pytest.raises(ValueError):
        ExamplePool.load(path)
