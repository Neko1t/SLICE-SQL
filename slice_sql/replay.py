"""Measure the effect of execution feedback on fixed generations, without model calls."""

import argparse
import json
from pathlib import Path
from statistics import mean

from .data import load_cases
from .evaluation import VALID, _dump, _hash, equal
from .execution import execute
from .feedback import choose
from .metrics import paired
from .model import Reply

PROFILES = ("no_c", "repair_only", "vote_only", "full", "any_initial", "any_final")


def _case(case, trace, meta):
    # Vote on the original generations, using the same SQL deduplication and tie breaks.
    db = case.task.db
    cfg = meta["config"]
    bounds = {"timeout": cfg["timeout"], "limit": cfg["limit"]}
    replies = [
        Reply(c["text"], logprob=c["logprob"]) for c in trace["calls"] if c["stage"] == "generate"
    ]
    if len(replies) != cfg["candidates"]:
        raise ValueError("Incomplete generated candidates")
    voted, initial = choose(db, replies, None, "", "", **bounds)
    gold = execute(db, case.gold, **bounds)
    if gold.status != trace["gold_status"]:
        raise ValueError("Gold execution mismatch")

    def matched(outcome):
        if gold.status not in VALID:
            return None
        return outcome.status in VALID and equal(
            outcome.rows, gold.rows, gold.ordered, meta["dataset"]
        )

    before, after = {}, {}
    for item, saved in zip(initial, trace["candidates"], strict=True):
        first = saved["history"][0]
        if (item.index, item.sql, item.outcome.status) != (
            saved["index"],
            first["sql"],
            first["status"],
        ):
            raise ValueError("Initial candidate mismatch")
        final = item.outcome if item.sql == saved["sql"] else execute(db, saved["sql"], **bounds)
        if final.status != saved["status"]:
            raise ValueError("Repaired candidate mismatch")
        before[item.index] = matched(item.outcome)
        after[item.index] = matched(final)
    if after[trace["winner"]] != trace["correct"]:
        raise ValueError("Saved result mismatch")
    return {
        "index": case.index,
        "db": case.db_id,
        "no_c": before[0],
        "repair_only": after[0],
        "vote_only": before[voted.index],
        "full": trace["correct"],
        "any_initial": any(before.values()) if gold.status in VALID else None,
        "any_final": any(after.values()) if gold.status in VALID else None,
    }


def saved_cases(run, questions, root, meta, index=None):
    if _hash(questions) != meta["questions"]:
        raise ValueError("Use the original questions file")
    if index is not None and index not in meta["ids"]:
        raise ValueError("Index outside the run sample")
    data = list(load_cases(questions, root, meta["dataset"]))
    for i in meta["ids"] if index is None else [index]:
        case = data[i]
        stat = case.task.db.stat()
        if meta["databases"].get(str(case.task.db)) != [stat.st_size, stat.st_mtime_ns]:
            raise ValueError("Database version mismatch")
        trace = json.loads((run / "traces" / f"{i:06}.json").read_text(encoding="utf8"))
        if (trace["index"], trace["db"], trace["question"]) != (i, case.db_id, case.task.question):
            raise ValueError("Saved question mismatch")
        yield case, trace


def replay(run: Path, questions: Path, root: Path):
    meta = json.loads((run / "manifest.json").read_text(encoding="utf8"))
    if (
        meta["profile"] != "full"
        or meta["config"]["candidates"] < 2
        or not meta["config"]["rounds"]
    ):
        raise ValueError("Use a full run with repair and voting enabled")
    rows = [_case(case, trace, meta) for case, trace in saved_cases(run, questions, root, meta)]

    scored = [row for row in rows if row["full"] is not None]
    scores = {key: [row[key] for row in scored] for key in PROFILES}
    comparisons = [
        ("repair_only", "no_c"),
        ("vote_only", "no_c"),
        ("full", "no_c"),
        ("full", "repair_only"),
        ("full", "vote_only"),
    ]
    return {
        "dataset": meta["dataset"],
        "scored": len(scored),
        "unscored": len(rows) - len(scored),
        "scores": {key: mean(values) if values else None for key, values in scores.items()},
        "effects": {f"{a}_vs_{b}": paired(scores[b], scores[a]) for a, b in comparisons if scored},
        "cases": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--questions", required=True, type=Path)
    parser.add_argument("--db-root", required=True, type=Path)
    options = parser.parse_args()
    results = replay(options.run, options.questions, options.db_root)
    _dump(options.run / "replay.json", results)
    print(json.dumps({k: v for k, v in results.items() if k != "cases"}, indent=2))
