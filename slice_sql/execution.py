"""Bounded SQLite execution for model predictions and reference queries."""

import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

import sqlglot
from sqlglot import exp

from .data import connect


@dataclass
class Outcome:
    status: str
    rows: list[tuple] = field(default_factory=list)
    error: str = ""
    ordered: bool = False
    seconds: float = 0


def parse(sql):
    statements = [s for s in sqlglot.parse(sql, read="sqlite") if s is not None]
    if len(statements) != 1 or not isinstance(statements[0], (exp.Select, exp.SetOperation)):
        raise ValueError("Expected a single SELECT query")
    return statements[0]


def _authorize(action, arg, name, db, source):
    if action == sqlite3.SQLITE_FUNCTION and (name or "").casefold() in {
        "load_extension",
        "readfile",
        "writefile",
        "fts3_tokenizer",
    }:
        return sqlite3.SQLITE_DENY
    if action in (
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        sqlite3.SQLITE_RECURSIVE,
    ):
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def execute(db: Path, sql: str, timeout: float = 30, limit: int = 10000) -> Outcome:
    if timeout <= 0 or limit <= 0:
        raise ValueError("Positive execution bounds required")
    start = perf_counter()
    try:
        ordered = bool(parse(sql).args.get("order"))
        with closing(connect(db)) as conn:
            conn.set_authorizer(_authorize)
            conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 8_000_000)
            conn.set_progress_handler(lambda: perf_counter() - start >= timeout, 1000)
            conn.execute("EXPLAIN QUERY PLAN " + sql).fetchall()
            rows = []
            size = 0
            for row in conn.execute(sql):
                if perf_counter() - start > timeout:
                    return Outcome("TIMEOUT", error="Time limit exceeded")
                size += sum(len(x) if isinstance(x, (str, bytes)) else 8 for x in row)
                if len(rows) >= limit or size > 16_000_000:
                    return Outcome("LIMIT", error="Result exceeds row or size limit")
                rows.append(row)
        status = "OK" if any(x is not None for row in rows for x in row) else "EMPTY"
        return Outcome(status, rows, ordered=ordered, seconds=perf_counter() - start)
    except (ValueError, sqlglot.errors.SqlglotError, sqlite3.Error, RecursionError) as exc:
        message = str(exc)
        if "interrupted" in message:
            status = "TIMEOUT"
        elif any(
            x in message
            for x in ("no such column", "no such table", "ambiguous column", "no such function")
        ):
            status = "SCHEMA"
        else:
            status = "SYNTAX"
        return Outcome(status, error=message[:600], seconds=perf_counter() - start)
