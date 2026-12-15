import json

from test_study import matrix


def test_report_shows_paired_moves_and_escapes_data(tmp_path):
    from slice_sql.study_report import render

    folder = matrix(tmp_path / "bird", "bird")
    for name in ("b0", "b1", "full"):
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
                        "correct": (i == 3 and name == "full") or (i == 8 and name == "b1"),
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

    assert page.count("<pre>") == 6 and page.count("B0 ·") == 2
    assert "相对 B0" in page and "相对 B1" in page and "效率分 VES" not in page

    for name in ("b0", "b1", "full"):
        path = folder / name / "upstream.json"
        data = json.loads(path.read_text())
        data.update(ves_percent=57.89, iterations=100, workers=6)
        path.write_text(json.dumps(data))
    page = render([folder])
    assert "B0 57.89，B1 57.89，FULL 57.89" in page and "100 轮" in page
    data.update(workers=1)
    path.write_text(json.dumps(data))
    assert "计时设置不同" in render([folder])

    import pytest

    path = folder / "b0" / "traces" / "000003.json"
    trace = json.loads(path.read_text())
    trace.update(question="different question")
    path.write_text(json.dumps(trace))
    with pytest.raises(ValueError, match="Mismatched case"):
        render([folder])


def test_small_p_values_keep_significant_digits():
    from slice_sql.study_report import _effect

    stats = dict(ci95=[0.05, 0.09], gains=100, losses=5, difference=0.07, pvalue=3.18e-17)
    assert "3.18e-17" in _effect({"upstream_full_vs_b1": stats}, "b1")
