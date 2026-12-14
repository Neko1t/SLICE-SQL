import json

from slice_sql.model import Model, Reply


def test_demo_cli_uses_real_sqlite_and_prints_trace(tmp_path, monkeypatch, capsys):
    from slice_sql.cli import main

    monkeypatch.chdir(tmp_path)

    def respond(self, prompt, **kwargs):
        if prompt.startswith("List potential"):
            return Reply('["Hong Kong"]')
        return Reply("SELECT count(*) FROM students WHERE region='HK' AND gender='F'")

    monkeypatch.setattr(Model, "ask", respond)
    assert (
        main(["--question", "How many female students from Hong Kong?", "--output", "out.json"])
        == 0
    )
    trace = json.loads((tmp_path / "out.json").read_text())
    assert trace["rows"] == [[3]]  # Alice, Carol and Faye, irrespective of enrollment
    assert trace["model"] == "qwen2.5-coder:7b"
    output = capsys.readouterr().out
    assert "HK" in output and "OK" in output and "SELECT" in output


def test_prepare_without_model(db, tmp_path):
    from slice_sql.cli import main

    assert main(["prepare", "--db", str(db), "--cache", str(tmp_path / "index")]) == 0
    assert len(list((tmp_path / "index").rglob("*.sqlite"))) == 1
