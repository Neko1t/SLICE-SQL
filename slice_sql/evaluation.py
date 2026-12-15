"""Local execution checks and resumable exports. These are not test-suite scores."""

import csv
import json
import random
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict
from hashlib import sha256
from itertools import islice
from statistics import mean
from time import perf_counter
from urllib.parse import urlsplit

import numpy as np

from .data import load_cases
from .execution import execute
from .metrics import diagnostics, retrieval_scores

VALID = ("OK", "EMPTY")


def equal(pred, gold, ordered, dataset):
    if dataset == "bird":
        return set(pred) == set(gold)
    return pred == gold if ordered else Counter(pred) == Counter(gold)


def _dump(path, content):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(content, ensure_ascii=False, indent=2, default=str), encoding="utf8")
    tmp.replace(path)


def _hash(path):
    return sha256(path.read_bytes()).hexdigest() if path else None


def _record(pipe, case, dataset):
    trace, schema = pipe.run_with_schema(case.task)
    rows = trace.pop("rows")
    ref = execute(case.task.db, case.gold, pipe.cfg.timeout, pipe.cfg.limit)
    valid = trace["status"] in VALID
    correct = valid and equal(rows, ref.rows, ref.ordered, dataset) if ref.status in VALID else None
    trace.update(
        index=case.index,
        db=case.db_id,
        difficulty=case.difficulty,
        valid=valid,
        correct=correct,
        gold_status=ref.status,
        returned_rows=len(rows),
        retrieval=retrieval_scores(trace, case.gold, schema),
    )
    return trace


def summarize(traces):
    scored = [r["correct"] for r in traces if r["correct"] is not None]
    elapsed = [r["timing"]["online"] for r in traces]
    tokens = [
        r["input_tokens"] + r["output_tokens"]
        for r in traces
        if r["input_tokens"] is not None and r["output_tokens"] is not None
    ]
    candidates = [c for r in traces for c in r["candidates"]]
    repairs = [c for c in candidates if len(c["history"]) > 1]
    return {
        "total": len(traces),
        **diagnostics(traces),
        "unscored": len(traces) - len(scored),
        "local_ex": mean(scored) if scored else None,
        "valid_rate": mean(r["valid"] for r in traces),
        "mean_tokens": mean(tokens) if len(tokens) == len(traces) else None,
        "mean_calls": mean(len(r["calls"]) for r in traces),
        "mean_seconds": mean(elapsed),
        "p50_seconds": float(np.percentile(elapsed, 50)),
        "p95_seconds": float(np.percentile(elapsed, 95)),
        "mean_stage_seconds": {
            k: mean(r["timing"][k] for r in traces) for k in traces[0]["timing"]
        },
        "initial_states": Counter(c["history"][0]["status"] for c in candidates),
        "final_states": Counter(c["status"] for c in candidates),
        "repairs": len(repairs),
        "repair_to_ok_rate": mean(c["status"] == "OK" for c in repairs) if repairs else None,
    }


def _export(out, dataset, cases, traces):
    # Never export model-generated write statements to third-party evaluators.
    def safe_sql(r):
        if not r["valid"]:
            return "SELECT slice_sql_invalid_prediction()"
        return r["sql"]

    _dump(
        out / "predictions.json",
        [{"index": r["index"], "db_id": r["db"], "sql": safe_sql(r)} for r in traces],
    )
    if dataset == "bird":
        _dump(
            out / "predict_dev.json",
            {str(i): safe_sql(r) + "\t----- bird -----\t" + r["db"] for i, r in enumerate(traces)},
        )
    else:
        (out / "pred.sql").write_text(
            "".join(" ".join(safe_sql(r).splitlines()) + "\n" for r in traces), encoding="utf8"
        )
    if dataset == "bird":
        _dump(
            out / "dev.json",
            [
                {
                    "question_id": c.index,
                    "difficulty": c.difficulty,
                    "db_id": c.db_id,
                    "question": c.task.question,
                    "evidence": c.task.evidence,
                    "SQL": c.gold,
                }
                for c in cases
            ],
        )
    (out / ("dev_gold.sql" if dataset == "bird" else "gold.sql")).write_text(
        "".join(" ".join(c.gold.splitlines()) + "\t" + c.db_id + "\n" for c in cases),
        encoding="utf8",
    )
    fields = [
        "index",
        "db",
        "difficulty",
        "correct",
        "valid",
        "status",
        "gold_status",
        "input_tokens",
        "output_tokens",
        "seconds",
    ]
    with (out / "cases.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for trace in traces:
            writer.writerow(trace | {"seconds": trace["timing"]["online"]})
    stats = summarize(traces)
    _dump(out / "metrics.json", stats)
    return stats


def _completed(process, cases, workers):
    """Bound unfinished questions even if the first SQL query is slow or fails."""
    if workers == 1:
        yield from map(process, cases)
        return
    # Question workers may wait for model calls, so the two pools must be separate.
    remaining = iter(sorted(cases, key=lambda case: case.db_id))
    with ThreadPoolExecutor(workers, thread_name_prefix="question") as pool:
        pending = {pool.submit(process, case) for case in islice(remaining, workers)}
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                yield future.result()
            pending.update(pool.submit(process, case) for case in islice(remaining, len(done)))


def evaluate(pipe, args):
    if not all((args.db_root, args.questions, args.output)):
        raise ValueError("eval requires --db-root, --questions and --output (directory)")
    if args.train and _hash(args.questions) == _hash(args.train):
        raise ValueError("Evaluation cases cannot be used as training examples")
    if args.take is not None and args.take < 1:
        raise ValueError("--take must be positive")
    data = load_cases(args.questions, args.db_root, args.dataset)
    if args.sample_seed is not None:
        cases = list(data)
        cases = sorted(
            random.Random(args.sample_seed).sample(cases, args.take or len(cases)),
            key=lambda c: c.index,
        )
    else:
        cases = list(islice(data, args.take))
    if not cases:
        raise ValueError("No evaluation cases")
    out = args.output
    folder = out / "traces"
    folder.mkdir(parents=True, exist_ok=True)
    endpoint = urlsplit(pipe.model.endpoint)
    manifest = {
        "dataset": args.dataset,
        "questions": _hash(args.questions),
        "train": _hash(args.train),
        "tables": _hash(args.tables),
        "sample_seed": args.sample_seed,
        "ids": [c.index for c in cases],
        "databases": {
            str(db): [db.stat().st_size, db.stat().st_mtime_ns] for db in {c.task.db for c in cases}
        },
        "model": args.model,
        "backend": args.backend,
        "host": endpoint.hostname,
        "port": endpoint.port if args.local_model is None else None,
        "logprobs": args.logprobs,
        "embedding": args.embedding,
        "config": asdict(pipe.cfg),
        "profile": args.profile,
    }
    file = out / "manifest.json"
    if args.workers != 1:
        manifest["workers"] = args.workers
    if args.max_inflight != 1:
        manifest["max_inflight"] = args.max_inflight
    if args.local_model is not None:
        manifest["local_model"] = [
            str(args.local_model),
            args.local_model.stat().st_size,
            args.local_model.stat().st_mtime_ns,
        ]
    if file.exists() and json.loads(file.read_text(encoding="utf8")) != manifest:
        raise ValueError("Run settings or data changed. Choose a new output directory.")
    if not file.exists() and any(folder.iterdir()):
        raise ValueError("Cannot resume traces with no manifest")
    _dump(file, manifest)
    traces = {}
    missing = []
    for case in cases:
        path = folder / f"{case.index:06}.json"
        if path.exists():
            traces[case.index] = json.loads(path.read_text(encoding="utf8"))
        else:
            missing.append(case)
    resumed = len(traces)
    if resumed:
        print(f"Resuming {resumed}/{len(cases)} saved traces", flush=True)

    def process(case):
        trace = _record(pipe, case, args.dataset)
        # Persist before returning so in-flight successes survive a sibling's failure.
        _dump(folder / f"{case.index:06}.json", trace)
        return trace

    start = perf_counter()
    for trace in _completed(process, missing, args.workers):
        traces[trace["index"]] = trace
        print(
            f"{len(traces)}/{len(cases)} #{trace['index']} {trace['db']} "
            f"{trace['status']} local_match={trace['correct']}",
            flush=True,
        )
    if missing:
        elapsed = perf_counter() - start
        timing = {
            "workers": args.workers,
            "max_inflight": args.max_inflight,
            "resumed": resumed,
            "new_cases": len(missing),
            "wall_seconds": elapsed,
            "cases_per_second": len(missing) / elapsed,
        }
        _dump(out / "run_timing.json", timing)
        print(json.dumps(timing))
    ordered = [traces[case.index] for case in cases]
    print(json.dumps(_export(out, args.dataset, cases, ordered), indent=2))
