"""Diagnostics for local validation, not a replacement for the official scripts."""

import csv
import json
from collections import Counter
from statistics import mean

import numpy as np
from scipy.stats import binomtest
from sqlglot import exp
from sqlglot.errors import SqlglotError

from .execution import parse


def retrieval_scores(trace, sql, schema):
    try:
        tree = parse(sql)
    except (SqlglotError, ValueError, RecursionError):
        return {}
    actual = {t.casefold(): {c.casefold() for c in cols} for t, cols in schema.tables.items()}
    kept = {(t.casefold(), c.casefold()) for t, cols in trace["schema"].items() for c in cols}
    aliases = {
        t.alias_or_name.casefold(): t.name.casefold()
        for t in tree.find_all(exp.Table)
        if t.name.casefold() in actual
    }
    tables = set(aliases.values())
    columns = set()
    for ref in tree.find_all(exp.Column):
        name = ref.name.casefold()
        if ref.table:
            owners = [aliases.get(ref.table.casefold(), ref.table.casefold())]
        else:
            owners = [t for t in tables if name in actual[t]]
        if len(owners) == 1 and name in actual.get(owners[0], set()):
            columns.add((owners[0], name))
    literals = {x.this for x in tree.find_all(exp.Literal) if x.is_string}
    hits = {h["value"] for h in trace["matches"]}
    selected = {t.casefold() for t in trace["schema"]}
    return {
        k: len(left & right) / len(left)
        for k, left, right in (
            ("table_recall", tables, selected),
            ("column_recall", columns, kept),
            ("column_precision", kept, columns if columns else kept),
            ("value_hit", literals, hits),
        )
        if left and (k != "column_precision" or columns)
    }


def paired(before, after):
    if not before or len(before) != len(after):
        raise ValueError("Need aligned, non-empty paired scores")
    delta = np.asarray(after, dtype=int) - np.asarray(before, dtype=int)
    counts = Counter(delta)
    n = counts[1] + counts[-1]
    rng = np.random.default_rng(42)
    samples = rng.multinomial(
        len(delta), np.array([counts[x] for x in [-1, 0, 1]]) / len(delta), size=10000
    )
    interval = np.quantile((samples[:, 2] - samples[:, 0]) / len(delta), [0.025, 0.975])
    return {
        "paired": len(delta),
        "difference": float(delta.mean()),
        "ci95": interval.tolist(),
        "gains": counts[1],
        "losses": counts[-1],
        "pvalue": float(binomtest(counts[1], n).pvalue) if n else 1.0,
    }


def compare(directories):
    rows = []
    baseline = {}
    reference = None
    for folder in directories:
        meta = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
        stamp = [meta[key] for key in ("dataset", "questions", "ids", "databases")]
        if reference is None:
            reference = stamp
        elif reference != stamp:
            raise ValueError("Compare exactly the same questions and database versions")
        with (folder / "cases.csv").open(encoding="utf8") as file:
            results = {int(r["index"]): r["correct"] for r in csv.DictReader(file)}
        if set(results) != set(meta["ids"]):
            raise ValueError("Incomplete run")
        row = {"model": meta["model"], "profile": meta["profile"], "run": folder.name}
        metrics = json.loads((folder / "metrics.json").read_text(encoding="utf8"))
        row.update(
            {
                key: metrics[key]
                for key in (
                    "total",
                    "unscored",
                    "local_ex",
                    "valid_rate",
                    "mean_tokens",
                    "mean_seconds",
                )
            }
        )
        if rows:
            common = [i for i in results if baseline[i] and results[i]]
            row.update(
                paired(
                    [baseline[i] == "True" for i in common], [results[i] == "True" for i in common]
                )
            )
        else:
            baseline = results
        rows.append(row)
    return rows


def diagnostics(traces):
    scores = {}
    for key in ("table_recall", "column_recall", "column_precision", "value_hit"):
        values = [r["retrieval"][key] for r in traces if key in r.get("retrieval", {})]
        if values:
            scores[key] = mean(values)
    by_level = {}
    for difficulty in sorted({r["difficulty"] for r in traces}):
        scored = [
            r["correct"]
            for r in traces
            if r["difficulty"] == difficulty and r["correct"] is not None
        ]
        by_level[difficulty] = {"scored": len(scored), "local_ex": mean(scored) if scored else None}
    return {"retrieval_macro": scores, "by_difficulty": by_level}
