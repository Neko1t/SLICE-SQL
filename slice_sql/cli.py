"""CLI for offline indexing and traced question answering."""

import argparse
import csv
import json
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import httpx
import yaml

from .data import Task
from .generation import ExamplePool
from .linking import make_encoder
from .model import Model
from .pipeline import Pipeline, settings

EXAMPLES = Path(__file__).parents[1] / "examples"
QUESTION = "How many female students from Hong Kong are enrolled in Artificial Intelligence?"


def school(cache):
    cache.mkdir(exist_ok=True, parents=True)
    path = cache / "school.sqlite"
    if not path.exists():
        with closing(sqlite3.connect(path)) as db:
            db.executescript((EXAMPLES / "school.sql").read_text(encoding="utf8"))
    return path


def write_json(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf8")


def positive_int(value):
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return count


def parser():
    p = argparse.ArgumentParser(description="SLICE-SQL on SQLite", allow_abbrev=False)
    p.add_argument(
        "command", choices=["ask", "prepare", "eval", "compare", "matrix"], default="ask", nargs="?"
    )
    p.add_argument("--runs", type=Path, nargs="+")
    p.add_argument("--profiles", nargs="+", default=["b1", "full", "no_a", "no_b", "no_c"])
    p.add_argument("--questions", type=Path)
    p.add_argument("--db-root", type=Path)
    p.add_argument("--take", type=int)
    p.add_argument("--sample-seed", type=int)
    p.add_argument("--question", default=QUESTION)
    p.add_argument("--evidence", default="")
    p.add_argument(
        "--db", type=Path, help="SQLite file. Defaults to the included synthetic school."
    )
    p.add_argument("--dataset", choices=["bird", "spider"], default="spider")
    p.add_argument("--tables", type=Path, help="Optional tables.json metadata")
    p.add_argument("--train", type=Path, help="Training question/SQL JSON, never a dev file")
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    p.add_argument("--output", type=Path)
    p.add_argument("--profile", default="full")
    p.add_argument("--config", type=Path, help="YAML overrides for a profile")
    p.add_argument("--seed", type=int)
    p.add_argument("--candidates", type=int)
    p.add_argument(
        "--workers",
        type=positive_int,
        default=1,
        help="Simultaneous questions in eval and matrix (default: 1)",
    )
    p.add_argument(
        "--max-inflight",
        type=positive_int,
        help="Maximum simultaneous model requests across all questions and stages (default: --workers)",
    )
    p.add_argument(
        "--embedding", help="Sentence Transformers model path or name, e.g. BAAI/bge-large-en-v1.5"
    )
    p.add_argument("--backend", choices=["openai", "ollama"], default="ollama")
    p.add_argument("--endpoint", help="Base URL, e.g. http://127.0.0.1:8080/v1")
    p.add_argument("--model", default="qwen2.5-coder:7b")
    p.add_argument("--key-env", help="Environment variable containing the requested service key")
    p.add_argument("--logprobs", action="store_true")
    return p


def build(args, http, shared=None, *, request_pool=None):
    extra = yaml.safe_load(args.config.read_text(encoding="utf8")) if args.config else {}
    for k in ("seed", "candidates"):
        if getattr(args, k) is not None:
            extra[k] = getattr(args, k)
    cfg = settings(args.profile, **extra)
    if args.command == "prepare":
        cfg = settings(args.profile, **(extra | {"few_shot": False}))
    train = args.train
    if not args.db and args.command == "ask" and not train:
        train = EXAMPLES / "train.json"
    if shared is None:
        shared = {}
    if cfg.few_shot and train and "pool" not in shared:
        shared["pool"] = ExamplePool.load(train)
    pool = shared.get("pool") if cfg.few_shot else None
    if args.embedding and (cfg.linking or cfg.values) and "encoder" not in shared:
        shared["encoder"] = make_encoder(args.embedding)
    meta = (
        {d["db_id"]: d for d in json.loads(args.tables.read_text(encoding="utf8"))}
        if args.tables
        else {}
    )
    endpoint = args.endpoint or (
        "http://127.0.0.1:11434" if args.backend == "ollama" else "http://127.0.0.1:8080/v1"
    )
    key = os.environ[args.key_env] if args.key_env else ""
    model = Model(http, args.backend, endpoint, args.model, key, args.logprobs)
    return Pipeline(
        model,
        cfg,
        pool,
        args.cache / "index",
        dataset=args.dataset,
        encoder=shared.get("encoder"),
        metadata=meta,
        request_pool=request_pool,
    )


def display(trace):
    print("Question:", trace["question"])
    print("A  Selected columns:", trace["schema"])
    print("   Join paths:", trace["joins"])
    print("B  Matched values:")
    for hit in trace["matches"]:
        print(f"   {hit['key']} -> {hit['table']}.{hit['column']} = {hit['value']!r}")
    print("C  Candidate execution:")
    for item in trace["candidates"]:
        print(f"   #{item['index'] + 1}  votes={item['votes']}")
        for step in item["history"]:
            print(f"    {step['status']} {step['sql']} {step['error']}")
    print("Final SQL:", trace["sql"])
    print("Result (first 10):", trace["rows"][:10])
    print(
        f"Calls: {len(trace['calls'])}  Tokens: {trace['input_tokens']} in / {trace['output_tokens']} out  Online: {trace['timing']['online']:.2f}s"
    )


def matrix(args, http, request_pool):
    from .evaluation import evaluate
    from .metrics import compare

    if not args.output or len(set(args.profiles)) != len(args.profiles):
        raise ValueError("Choose a matrix output directory and distinct profiles")
    if args.candidates is not None or args.config:
        raise ValueError("Use individual eval runs for custom overrides")
    shared = {}
    folders = []
    for name in args.profiles:
        cfg = settings(name)
        if cfg.few_shot and not args.train:
            raise ValueError("Provide --train for few-shot profiles")
    for name in args.profiles:
        folder = args.output / name
        options = argparse.Namespace(**(vars(args) | {"profile": name, "output": folder}))
        if not (settings(name).linking or settings(name).values):
            options.embedding = None
        evaluate(build(options, http, shared, request_pool=request_pool), options)
        folders.append(folder)
    rows = compare(folders)
    write_json(args.output / "comparison.json", rows)
    with (args.output / "comparison.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    return 0


def run(args):
    if args.workers != 1 and args.command not in ("eval", "matrix"):
        raise ValueError("--workers applies to eval and matrix only")
    if args.max_inflight is None:
        args.max_inflight = args.workers
    if args.command == "compare":
        from .metrics import compare

        if not args.runs or len(args.runs) < 2:
            raise ValueError("Use --runs BASE_DIR RUN_DIR [RUN_DIR ...]")
        rows = compare(args.runs)
        print(json.dumps(rows, indent=2))
        if args.output:
            write_json(args.output, rows)
        return 0
    limits = httpx.Limits(
        max_connections=args.max_inflight, max_keepalive_connections=args.max_inflight
    )
    requests = (
        ThreadPoolExecutor(args.max_inflight, thread_name_prefix="model")
        if args.max_inflight > 1 or args.workers > 1
        else nullcontext()
    )
    with (
        httpx.Client(timeout=180, trust_env=False, limits=limits) as http,
        requests as request_pool,
    ):
        if args.command == "matrix":
            return matrix(args, http, request_pool)
        pipe = build(args, http, request_pool=request_pool)
        if args.command == "eval":
            from .evaluation import evaluate

            evaluate(pipe, args)
            return 0
        db = args.db or school(args.cache)
        if args.command == "prepare":
            start = perf_counter()
            prepared = pipe.prepare(db)
            print(db, len(prepared.schema.tables), "tables", f"{perf_counter() - start:.2f}s")
            if prepared.index:
                print(prepared.index.file, prepared.index.file.stat().st_size, "bytes")
            return 0
        trace = pipe.run(Task(db, args.question, args.evidence))
        trace.update(
            model=args.model,
            max_inflight=args.max_inflight,
            profile=args.profile,
            config=asdict(pipe.cfg),
            embedding=args.embedding,
            backend=args.backend,
        )
        display(trace)
        if args.output:
            write_json(args.output, trace)
        return 0 if trace["status"] in ("OK", "EMPTY") else 1


def main(argv=None, *, local_model=None):
    p = parser()
    args = p.parse_args(argv)
    args.local_model = local_model
    try:
        return run(args)
    except (
        OSError,
        KeyError,
        ValueError,
        TypeError,
        ImportError,
        sqlite3.Error,
        httpx.HTTPError,
        yaml.YAMLError,
    ) as exc:
        p.error(str(exc))
