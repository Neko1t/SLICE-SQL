"""Module C. Preserve every attempt, including empty answers and failed repairs."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from rapidfuzz import process
from sqlglot.errors import SqlglotError

from .execution import Outcome, execute, parse
from .model import extract_sql


@dataclass
class Candidate:
    sql: str
    outcome: Outcome
    index: int
    logprob: float | None
    history: list = field(default_factory=list)
    votes: int = 0


def result_key(rows, ordered):
    def typed(x):
        if isinstance(x, float):
            x = round(x, 4)
        return ("null",) if x is None else ("value", str(x))

    data = tuple(tuple(typed(x) for x in row) for row in rows)
    return (ordered, data if ordered else frozenset(Counter(data).items()))


def _hint(outcome, columns):
    if outcome.status == "SCHEMA":
        name = outcome.error.split(":")[-1].strip()
        near = [s for s, _, _ in process.extract(name, columns.splitlines(), limit=3)]
        return "Check these actual fields: " + ", ".join(near)
    if outcome.status == "EMPTY":
        return "Check stored values and joins. Keep all requested conditions. An empty result may be correct."
    if outcome.status in ("LIMIT", "TIMEOUT"):
        return "Avoid cross joins. Check join keys and aggregation."
    return "Return one valid read-only SQLite SELECT."


def choose(db, replies, repair, context, columns, *, rounds=2, timeout=30, limit=10000):
    seen = set()
    candidates = []
    groups = defaultdict(list)
    for i, reply in enumerate(replies):
        sql = extract_sql(reply.text)
        try:
            signature = parse(sql).sql(dialect="sqlite")
        except (ValueError, SqlglotError, RecursionError):
            signature = sql
        if signature in seen:
            continue
        seen.add(signature)
        history = []
        fallback = None
        for attempt in range(rounds + 1 if repair else 1):
            outcome = execute(db, sql, timeout, limit)
            history.append(
                {
                    "sql": sql,
                    "status": outcome.status,
                    "error": outcome.error,
                    "seconds": outcome.seconds,
                    "rows": len(outcome.rows),
                }
            )
            candidate = Candidate(sql, outcome, i, reply.logprob, history)
            if attempt == 0:
                fallback = candidate
            if outcome.status == "OK":
                break
            if outcome.status == "EMPTY" and fallback.outcome.status != "EMPTY":
                fallback = candidate
            if not repair or attempt >= rounds:
                candidate = fallback
                break
            reply = repair(
                f"{context}\nPrevious SQL: {sql}\nStatus: {outcome.status}. {outcome.error}\n{_hint(outcome, columns)}\nCorrect the SQL. Return SQL only."
            )
            sql = extract_sql(reply.text)
        candidates.append(candidate)
        if candidate.outcome.status in ("OK", "EMPTY"):
            groups[result_key(candidate.outcome.rows, candidate.outcome.ordered)].append(candidate)
    if not candidates:
        raise ValueError("Need at least one candidate")
    for group in groups.values():
        for item in group:
            item.votes = len(group)
    if not groups:
        return candidates[0], candidates

    def priority(c):
        return (
            c.votes,
            c.outcome.status == "OK",
            c.index == 0,
            c.logprob if c.logprob is not None else float("-inf"),
        )

    return max(candidates, key=priority), candidates
