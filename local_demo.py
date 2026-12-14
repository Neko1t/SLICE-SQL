"""Run a local Qwen GGUF without installing a global service."""

import os
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / ".local"


def arguments(argv, port):
    if any(
        arg.split("=")[0] in {"--endpoint", "--backend", "--key-env", "--model"} for arg in argv
    ):
        raise ValueError("Use main.py for external model servers")
    options = [
        "--endpoint",
        f"http://127.0.0.1:{port}/v1",
        "--backend",
        "openai",
        "--model",
        "qwen2.5-coder:7b",
    ]
    if not argv:
        target = ROOT / "results" / datetime.now().strftime("demo-%Y%m%d-%H%M%S.json")
        options += ["--output", str(target)]
        print("Saving trace to", target, flush=True)
    return [*argv, *options]


def wait_for_model(proc, port):
    with httpx.Client(timeout=2, trust_env=False) as http:
        start = time.monotonic()
        while time.monotonic() - start < 120:
            if proc.poll() is not None:
                raise RuntimeError("Model exited. Check .local/server.log")
            try:
                if http.get(f"http://127.0.0.1:{port}/health").status_code == 200:
                    return
            except httpx.TransportError:
                pass
            time.sleep(0.5)
        raise RuntimeError("Model startup timed out. Check .local/server.log")


def main(argv):
    from slice_sql.cli import main as cli

    if "--help" in argv or "-h" in argv or argv[:1] in (["prepare"], ["compare"]):
        return cli(argv)
    server = LOCAL / "llama" / ("llama-server.exe" if os.name == "nt" else "llama-server")
    model = LOCAL / "qwen.gguf"
    if not server.is_file() or not model.is_file():
        raise SystemExit("Missing .local/llama/llama-server or .local/qwen.gguf. See README.md.")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    args = arguments(argv, port)
    command = [
        str(server),
        "-m",
        str(model),
        "--alias",
        "qwen2.5-coder:7b",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-ngl",
        "auto",
        "-c",
        "8192",
        "-np",
        "1",
        "--no-webui",
    ]
    with (LOCAL / "server.log").open("w") as log:
        proc = subprocess.Popen(
            command,
            stdout=log,
            stderr=log,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            wait_for_model(proc, port)
            return cli(args, local_model=model)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
