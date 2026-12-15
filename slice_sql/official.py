"""Use upstream scoring functions on saved predictions. No model calls."""

import argparse
import importlib.util
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean
from time import perf_counter
from types import SimpleNamespace

import httpx

from .data import connect
from .execution import parse

SPIDER = "https://raw.githubusercontent.com/taoyds/test-suite-sql-eval/master/"
BIRD = "https://raw.githubusercontent.com/AlibabaResearch/DAMO-ConvAI/main/bird/llm/src/"
PIN = {
    "parse.py": (SPIDER, "ef04211a6e1c1e142571157f5c1999613e3451084c044083b2de1977f1f622c5"),
    "exec_eval.py": (SPIDER, "29d034db28904490c28037537a14fbb0150b6e86cef0049076c0511d6b6b77f7"),
    "evaluation.py": (BIRD, "2f591e559dc2d97e5b35d5b656e80b0c2edf968f0bb5a78ddfd1d88b4bbbc472"),
    "evaluation_ves.py": (BIRD, "07e0b691d934cc2da3d8e050184724306be8213d4f346af95c4c780b58448058"),
}


def load_tool(folder, filename, fetch):
    root, digest = PIN[filename]
    path = folder / filename
    if fetch and not path.exists():
        content = (
            httpx.get(root + filename, timeout=60, follow_redirects=True).raise_for_status().content
        )
    else:
        content = path.read_bytes()
    if sha256(content).hexdigest() != digest:
        raise ValueError(f"Unexpected upstream contents: {filename}. Check the pinned version.")
    if not path.exists():
        folder.mkdir(exist_ok=True, parents=True)
        path.write_bytes(content)
    # Run exactly the verified bytes, without loading pyc or arbitrary siblings.
    module = importlib.util.module_from_spec(
        importlib.util.spec_from_file_location(path.stem, path)
    )
    exec(compile(content, str(path), "exec"), module.__dict__)
    module.sqlite3 = SimpleNamespace(connect=lambda db: connect(Path(db)))
    return module


def pairs(run, dataset, root):
    gold = (
        (run / ("dev_gold.sql" if dataset == "bird" else "gold.sql"))
        .read_text(encoding="utf8")
        .splitlines()
    )
    predictions = json.loads((run / "predictions.json").read_text(encoding="utf8"))
    if not predictions:
        raise ValueError("No predictions")
    for row, line in zip(predictions, gold, strict=True):
        sql, name = line.rsplit("\t", 1)
        path = (root / name / f"{name}.sqlite").resolve()
        if name != row["db_id"] or not path.is_relative_to(root.resolve()) or not path.exists():
            raise ValueError("Mismatched database or prediction order")
        parse(row["sql"])
        parse(sql)
        yield row["index"], str(path), row["sql"], sql


def _bird_batch(rows, *, folder, iterations, ex_only, fetch=False):
    # Workers load only the hash-pinned modules. Never pass live SQLite handles
    # or dynamically imported modules between processes.
    ex = load_tool(folder, "evaluation.py", fetch)
    if not ex_only:
        ves = load_tool(folder, "evaluation_ves.py", fetch)
        # Keep the pinned SQL timing loop, but avoid zero-length measurements
        # from Windows' wall clock. Only this module sees the replacement.
        ves.time = SimpleNamespace(time=perf_counter)
    scores = []
    for i, db, pred, gold in rows:
        ok = ex.execute_model(pred, gold, db, i, 30)["res"]
        if ex_only:
            scores.append({"index": i, "match": ok})
            continue
        ratio = ves.execute_model(pred, gold, db, i, iterations, 30)["time_ratio"] if ok else 0
        if ok and (ratio <= 0 or not isfinite(ratio)):
            efficiency = None
        else:
            efficiency = sqrt(ratio)
        scores.append({"index": i, "match": ok, "efficiency": efficiency})
    return scores


def score(run, root, fetch=False, iterations=100, *, ex_only=False, workers=1):
    meta = json.loads((run / "manifest.json").read_text(encoding="utf8"))
    dataset = meta["dataset"]
    if workers < 1 or (dataset != "bird" and workers != 1):
        raise ValueError("Choose a positive worker count for BIRD only")
    folder = Path(".local") / (dataset + "-tools")
    rows = list(pairs(run, dataset, root))
    if [row[0] for row in rows] != meta["ids"]:
        raise ValueError("Prediction indices differ from run manifest")
    scores = []
    if dataset == "bird":
        batch = partial(_bird_batch, folder=folder, iterations=iterations, ex_only=ex_only)
        if workers == 1:
            scores = batch(rows, fetch=fetch)
        else:
            # Fetch before starting children to avoid races on the script cache.
            if fetch:
                batch([], fetch=True)
            groups = (rows[i : i + 8] for i in range(0, len(rows), 8))
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for group in pool.map(batch, groups):
                    scores.extend(group)
        failed = [r["index"] for r in scores if not ex_only and r["efficiency"] is None]
        if ex_only:
            report = {"ves_percent": None, "iterations": 0}
        else:
            report = {
                "ves_percent": None if failed else 100 * mean(r["efficiency"] for r in scores),
                "ves_clock": "time.perf_counter",
                "ves_failed_ids": failed,
                "iterations": iterations,
            }
        report["workers"] = workers
    else:
        previous = sys.modules.get("parse")
        try:
            sys.modules["parse"] = load_tool(folder, "parse.py", fetch)
            ex = load_tool(folder, "exec_eval.py", fetch)
        finally:
            if previous is None:
                sys.modules.pop("parse", None)
            else:
                sys.modules["parse"] = previous
        for i, db, pred, gold in rows:
            ok = ex.eval_exec_match(db, pred, gold, False, True, False)
            scores.append({"index": i, "match": ok})
        report = {
            "sqlite_files_per_db": {
                Path(db).stem: len(list(Path(db).parent.glob("*.sqlite"))) for _, db, _, _ in rows
            },
            "plug_value": False,
            "keep_distinct": True,
        }
    report.update(
        dataset=dataset, ex=mean(r["match"] for r in scores), count=len(scores), cases=scores
    )
    # A quick EX check must never overwrite a completed timing experiment.
    file = "upstream_ex.json" if dataset == "bird" and ex_only else "upstream.json"
    (run / file).write_text(json.dumps(report, indent=2), encoding="utf8")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--db-root", required=True, type=Path)
    p.add_argument(
        "--fetch", action="store_true", help="Download missing, SHA256-pinned evaluator sources"
    )
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--workers", type=int, default=1, help="CPU processes for BIRD scoring only")
    p.add_argument(
        "--ex-only",
        action="store_true",
        help="Skip BIRD efficiency timing and write upstream_ex.json separately",
    )
    args = p.parse_args()
    if args.iterations < 2:
        p.error("VES requires repeated timings")
    print(
        json.dumps(
            score(
                args.run,
                args.db_root,
                args.fetch,
                args.iterations,
                ex_only=args.ex_only,
                workers=args.workers,
            ),
            indent=2,
        )
    )
