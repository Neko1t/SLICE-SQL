import pytest

from slice_sql.data import Task
from slice_sql.generation import Example, ExamplePool
from slice_sql.model import Reply


class FixtureModel:
    def __init__(self, outputs):
        self.seq = iter(outputs)

    def ask(self, prompt, temperature=0, seed=0):
        return Reply(next(self.seq), 8, 3)


def test_full_pipeline_keeps_intermediate_results_and_repairs(db, tmp_path):
    from slice_sql.pipeline import Pipeline, settings

    pool = ExamplePool([Example("Which cats?", "SELECT name FROM cats")])
    model = FixtureModel(
        [
            '["Hong Kong","female"]',
            "SELECT name FROM students",
            "SELECT bad FROM students",
            "select 'A'",
            "select 'B'",
            "select 'C'",
            "select 'D'",
            "SELECT name FROM students",
        ]
    )
    task = Task(db, "Find female students from Hong Kong", "Use region")
    trace = Pipeline(model, settings("full"), pool, tmp_path).run(task)
    assert trace["candidates"][0]["history"][0]["status"] == "SCHEMA"
    assert trace["candidates"][0]["history"][1]["status"] == "OK"
    assert trace["rows"] == [("Alice",), ("Bob",), ("Carol",)]
    assert trace["input_tokens"] == 64 and trace["output_tokens"] == 24
    assert "HK" in {m["value"] for m in trace["matches"]}
    main = next(call for call in trace["calls"] if call["stage"] == "generate")
    assert "Use region" in main["prompt"] and "Which cats?" in main["prompt"]


def test_b0_no_leak_or_repair(db, tmp_path):
    from slice_sql.pipeline import Pipeline, settings

    trace = Pipeline(
        FixtureModel(["select missing from students"]), settings("b0"), None, tmp_path
    ).run(Task(db, "Who?"))
    assert len(trace["calls"]) == 1 and trace["status"] == "SCHEMA"
    assert not trace["matches"] and not trace["joins"]
    assert settings("no_b").values is False
    assert settings("no_c").candidates == 1
    assert settings("vote_only").rounds == 0
    assert settings("repair_only").candidates == 1


def test_config_errors_fail_fast(tmp_path):
    from slice_sql.pipeline import Pipeline, settings

    with pytest.raises(ValueError):
        Pipeline(None, settings("b1"), None, tmp_path)
    with pytest.raises(ValueError):
        settings("full", candidates=0)
