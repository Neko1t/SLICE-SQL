"""CLI for offline indexing and traced question answering."""

import argparse
import json
import os
import sqlite3
from contextlib import closing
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


def parser():
    p = argparse.ArgumentParser(description="SLICE-SQL on SQLite", allow_abbrev=False)
    p.add_argument(
        "command", choices=["ask", "prepare", "eval", "compare"], default="ask", nargs="?"
    )
    p.add_argument("--runs", type=Path, nargs="+")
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
        "--embedding", help="Sentence Transformers model path or name, e.g. BAAI/bge-large-en-v1.5"
    )
    p.add_argument("--backend", choices=["openai", "ollama"], default="ollama")
    p.add_argument("--endpoint", help="Base URL, e.g. http://127.0.0.1:8080/v1")
    p.add_argument("--model", default="qwen2.5-coder:7b")
    p.add_argument("--key-env", help="Environment variable containing the requested service key")
    p.add_argument("--logprobs", action="store_true")
    return p


def build(args, http):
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
    pool = ExamplePool.load(train) if cfg.few_shot and train else None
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
        encoder=make_encoder(args.embedding),
        metadata=meta,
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


def run(args):
    if args.command == "compare":
        from .metrics import compare

        if not args.runs or len(args.runs) < 2:
            raise ValueError("Use --runs BASE_DIR RUN_DIR [RUN_DIR ...]")
        rows = compare(args.runs)
        print(json.dumps(rows, indent=2))
        if args.output:
            write_json(args.output, rows)
        return 0
    with httpx.Client(timeout=180, trust_env=False) as http:
        pipe = build(args, http)
        if args.command == "eval":
            from .evaluation import evaluate

            evaluate(pipe, args)
            return 0
        db = args.db or school(args.cache)
        if args.command == "prepare":
            start = perf_counter()
            pipe.prepare(db)
            print(db, len(pipe.schema.tables), "tables", f"{perf_counter() - start:.2f}s")
            if pipe.index:
                print(pipe.index.file, pipe.index.file.stat().st_size, "bytes")
            return 0
        trace = pipe.run(Task(db, args.question, args.evidence))
        trace.update(
            model=args.model,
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
