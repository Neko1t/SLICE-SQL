from pathlib import Path

import pytest


def test_misaligned_exports_rejected(tmp_path):
    from slice_sql.official import pairs

    (tmp_path / "predictions.json").write_text('[{"db_id":"a","sql":"SELECT 1","index":0}]')
    (tmp_path / "gold.sql").write_text("SELECT 1\tb\n")
    with pytest.raises(ValueError):
        list(pairs(tmp_path, "spider", Path(".")))


def test_modified_external_tool_rejected(tmp_path):
    from slice_sql.official import load_tool

    (tmp_path / "parse.py").write_text("raise RuntimeError('must not run')")
    with pytest.raises(ValueError):
        load_tool(tmp_path, "parse.py", False)
