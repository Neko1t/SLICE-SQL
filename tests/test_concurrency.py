import json
from threading import Barrier, Event, Lock

import pytest

from slice_sql.cli import main
from slice_sql.model import Model, Reply


def test_candidate_requests_overlap_but_keep_seeds_order_and_first_tie_break(tmp_path, monkeypatch):
    gate = Barrier(2, timeout=5)
    second = Event()
    lock = Lock()
    active = peak = 0
    finished = []

    def respond(self, prompt, *, temperature, seed):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        gate.wait()
        if seed == 42:
            assert second.wait(5)
        with lock:
            finished.append(seed)
            active -= 1
        if seed == 43:
            second.set()
        return Reply(f"SELECT {seed}", 4, 2)

    monkeypatch.setattr(Model, "ask", respond)
    out = tmp_path / "trace.json"
    assert (
        main(
            [
                "--profile",
                "b0",
                "--candidates",
                "4",
                "--max-inflight",
                "2",
                "--cache",
                str(tmp_path),
                "--output",
                str(out),
            ]
        )
        == 0
    )
    trace = json.loads(out.read_text(encoding="utf8"))
    assert peak == 2 and finished[0] == 43
    assert [c["seed"] for c in trace["calls"]] == [42, 43, 44, 45]
    assert [c["temperature"] for c in trace["calls"]] == [0, 0.7, 0.7, 0.7]
    assert [c["sql"] for c in trace["candidates"]] == [f"SELECT {i}" for i in range(42, 46)]
    assert trace["winner"] == 0 and trace["sql"] == "SELECT 42"
    assert trace["input_tokens"] == 16 and trace["output_tokens"] == 8


def test_reject_nonpositive_request_limit():
    with pytest.raises(SystemExit):
        main(["--max-inflight", "0"])
