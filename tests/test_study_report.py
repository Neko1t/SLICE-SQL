import json

from test_study import matrix


def test_report_shows_paired_moves_and_escapes_data(tmp_path):
    from slice_sql.study_report import render

    folder = matrix(tmp_path / "bird", "bird")
    for name in ("b1", "full"):
        traces = folder / name / "traces"
        traces.mkdir()
        for i in (3, 8):
            (traces / f"{i:06}.json").write_text(
                json.dumps(
                    {
                        "index": i,
                        "question": "<img src=x onerror=bad>",
                        "db": "test",
                        "sql": "SELECT 'a<b'",
                        "status": "OK",
                        "correct": (i == 3) == (name == "full"),
                    }
                )
            )
    page = render([folder])
    assert "1 / 2" in page and "50.0%" in page
    assert "新增答对" in page and "由对变错" in page
    assert "仅修复" in page and "仅投票" in page
    assert "<img" not in page and "&lt;img" in page and "a&lt;b" in page
    assert "Content-Security-Policy" in page
    assert "新增答对 · 0 题" in page and "两组都对 · 1 题" in page
    assert "完整流程上游单库 EX" in page
