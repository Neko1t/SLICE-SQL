"""Run the same instrumented pipeline for baselines, ablations and full inference."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Lock
from time import perf_counter

import yaml

from .data import Schema, Task, schema
from .feedback import choose
from .generation import prompt
from .linking import Linker
from .model import extract_sql
from .values import ValueIndex


@dataclass(frozen=True)
class Config:
    few_shot: bool = True
    linking: bool = True
    values: bool = True
    extract_entities: bool = True
    paths: bool = True
    infer: bool = True
    top_tables: int = 4
    top_columns: int = 6
    small: int = 30
    alpha: float = 0.6
    beta: float = 0.5
    threshold: float = 0.1
    candidates: int = 5
    rounds: int = 2
    timeout: float = 30
    limit: int = 10000
    seed: int = 42

    def __post_init__(self):
        for field, value in asdict(self).items():
            if type(value) is not type(getattr(Config, field)) and not (
                type(getattr(Config, field)) is float and type(value) is int
            ):
                raise ValueError(f"Invalid type: {field}")
        if (
            min(self.top_tables, self.top_columns, self.candidates, self.timeout, self.limit) <= 0
            or not 0 <= self.rounds <= 2
            or not 0 <= self.alpha <= 1
        ):
            raise ValueError("Invalid retrieval, decoding or execution bounds")


def settings(name, **changes):
    profiles = yaml.safe_load(
        (Path(__file__).parents[1] / "configs/profiles.yaml").read_text(encoding="utf8")
    )
    if name not in profiles:
        raise ValueError(f"Unknown profile {name}. Choose from {', '.join(profiles)}")
    return Config(**(profiles[name] | changes))


def entities(text):
    try:
        values = json.loads(text[text.index("[") : text.rindex("]") + 1])
        return [v[:150] for v in values if isinstance(v, str)][:20]
    except (ValueError, TypeError):
        return []


@dataclass(frozen=True)
class Prepared:
    schema: Schema
    linker: Linker | None
    index: ValueIndex | None


class Pipeline:
    def __init__(
        self,
        model,
        config,
        pool,
        cache,
        *,
        dataset="spider",
        encoder=None,
        metadata=None,
        request_pool=None,
    ):
        if config.few_shot and pool is None:
            raise ValueError("Few-shot profiles require a training pool")
        self.model = model
        self.request_pool = request_pool
        self.cfg = config
        self.pool = pool
        self.cache = cache
        self.encoder = encoder
        self.metadata = metadata or {}
        self.shots = 3 if dataset == "bird" else 5
        self._stamp = None
        self._prepare_lock = Lock()

    def prepare(self, db):
        # Build a cold index once. Each active question retains its own snapshot
        # when the next database replaces the one-entry cache.
        with self._prepare_lock:
            stamp = (db, db.stat().st_mtime_ns)
            if stamp != self._stamp:
                s = schema(db, self.metadata.get(db.stem))
                if not s.tables:
                    raise ValueError(f"No tables in {db}")
                self._current = Prepared(
                    s,
                    Linker(db, s, self.encoder, self.cfg.infer) if self.cfg.linking else None,
                    ValueIndex(db, s, self.cache, self.encoder) if self.cfg.values else None,
                )
                self._stamp = stamp
            return self._current

    def run(self, task: Task):
        trace, _ = self.run_with_schema(task)
        return trace

    def run_with_schema(self, task: Task):
        cfg = self.cfg
        clock = perf_counter()
        prepared = self.prepare(task.db)
        start = perf_counter()
        times = {"prepare": start - clock}
        calls = []

        def send(request):
            message, temp, offset = request
            return self.model.ask(message, temperature=temp, seed=cfg.seed + offset)

        def ask_many(stage, requests):
            # Only the question thread updates the trace. Executor.map preserves
            # candidate indices for deduplication and tie-breaking, even on slow replies.
            dispatch = self.request_pool.map if self.request_pool else map
            replies = list(dispatch(send, requests))
            for (message, temp, offset), reply in zip(requests, replies, strict=True):
                calls.append(
                    {
                        "stage": stage,
                        "prompt": message,
                        "temperature": temp,
                        "seed": cfg.seed + offset,
                        **asdict(reply),
                    }
                )
            return replies

        def ask(stage, message):
            return ask_many(stage, [(message, 0, 0)])[0]

        text = task.question + " " + task.evidence
        matches = []
        if prepared.index:
            extra = []
            if cfg.extract_entities:
                msg = (
                    "List potential names, locations, numbers and filter values as a JSON array of strings only.\n"
                    + text
                )
                extra = entities(ask("entities", msg).text)
            matches = prepared.index.search(text, extra)
        times["values"] = perf_counter() - start
        mark = perf_counter()
        slim, joins = prepared.schema, []
        if prepared.linker:
            slim, joins = prepared.linker.select(
                text,
                matches,
                top_tables=cfg.top_tables,
                top_columns=cfg.top_columns,
                small=cfg.small,
                paths=cfg.paths,
                alpha=cfg.alpha,
                beta=cfg.beta,
                threshold=cfg.threshold,
            )
        times["linking"] = perf_counter() - mark
        mark = perf_counter()
        context = prompt(task, slim, (), matches, joins)
        ranked = []
        if cfg.few_shot:
            draft = extract_sql(ask("draft", context).text)
            names = [
                *slim.tables,
                *(n for fields in slim.tables.values() for n in fields),
                *(m.value for m in matches),
            ]
            ranked = self.pool.rank(task.question, names, draft)
        times["examples"] = perf_counter() - mark
        mark = perf_counter()
        requests = []
        for i in range(cfg.candidates):
            offset = (self.shots * i) % len(ranked) if ranked else 0
            selected = (ranked[offset:] + ranked[:offset])[: self.shots]
            message = prompt(task, slim, selected, matches, joins)
            requests.append((message, 0.7 if i else 0, i))
        replies = ask_many("generate", requests)
        times["generate"] = perf_counter() - mark
        mark = perf_counter()

        def repair(message):
            return ask("repair", message)

        columns = "\n".join(
            f"{t}.{c}" for t, fields in prepared.schema.tables.items() for c in fields
        )
        winner, items = choose(
            task.db,
            replies,
            repair if cfg.rounds else None,
            context,
            columns,
            rounds=cfg.rounds,
            timeout=cfg.timeout,
            limit=cfg.limit,
        )
        times["feedback"] = perf_counter() - mark
        times["online"] = perf_counter() - start

        def total(key):
            return (
                sum(call[key] for call in calls)
                if all(call[key] is not None for call in calls)
                else None
            )

        trace = {
            "question": task.question,
            "evidence": task.evidence,
            "db": task.db.stem,
            "schema": {t: list(cols) for t, cols in slim.tables.items()},
            "joins": joins,
            "inferred": prepared.linker.inferred if prepared.linker else [],
            "matches": [asdict(m) for m in matches],
            "calls": calls,
            "timing": times,
            "input_tokens": total("input_tokens"),
            "output_tokens": total("output_tokens"),
            "candidates": [
                {
                    "index": c.index,
                    "sql": c.sql,
                    "status": c.outcome.status,
                    "history": c.history,
                    "votes": c.votes,
                }
                for c in items
            ],
            "winner": winner.index,
            "votes": winner.votes,
            "sql": winner.sql,
            "status": winner.outcome.status,
            "ordered": winner.outcome.ordered,
            "rows": winner.outcome.rows,
        }
        return trace, prepared.schema
