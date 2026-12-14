import json


def test_offline_report_escapes_values_and_shows_repairs(tmp_path):
    from slice_sql.report import render

    data = {
        "model": "test",
        "question": "<script>alert(1)</script>",
        "status": "OK",
        "schema": {"example": ["id"]},
        "matches": [],
        "joins": [],
        "sql": "SELECT 2",
        "rows": [[2]],
        "winner": 0,
        "votes": 1,
        "timing": {"online": 2.3},
        "calls": [{"stage": "generate"}],
        "input_tokens": 55,
        "output_tokens": 4,
        "candidates": [
            {
                "index": 0,
                "votes": 1,
                "history": [
                    {"sql": "SELECT typo", "error": "no such column", "status": "SCHEMA"},
                    {"sql": "SELECT 2", "status": "OK", "error": ""},
                ],
            }
        ],
    }
    d = tmp_path / "trial"
    d.mkdir()
    (d / "manifest.json").write_text(
        json.dumps({"dataset": "bird", "profile": "full", "embedding": None, "model": "test"})
    )
    (d / "metrics.json").write_text(
        json.dumps(
            {"local_ex": 0.25, "total": 4, "unscored": 0, "mean_seconds": 5, "mean_tokens": 100}
        )
    )
    html = render(data, [d])
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert "SELECT typo" in html and "no such column" in html and "SELECT 2" in html
    assert "25.0%" in html and "bird" in html.lower()
    assert "1 row," in html and "1 repair " in html and "1 vote<" in html
    assert "1 of 4" in html
