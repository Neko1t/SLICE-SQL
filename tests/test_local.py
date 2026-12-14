import sys

import pytest


def test_local_runner_does_not_allow_remote_override():
    from local_demo import arguments

    with pytest.raises(ValueError):
        arguments(["--endpoint", "https://example.com"], 18089)
    args = arguments(["--profile", "b0", "--question", "hello"], 18089)
    assert "http://127.0.0.1:18089/v1" in args and "b0" in args


def test_failed_service_exits_without_waiting():
    import subprocess

    from local_demo import wait_for_model

    proc = subprocess.Popen([sys.executable, "-c", "raise SystemExit(1)"])
    proc.wait()
    with pytest.raises(RuntimeError):
        wait_for_model(proc, 18089)
