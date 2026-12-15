"""Combine aligned local, upstream and replay scores without exporting database contents."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from .evaluation import _dump
from .metrics import paired
from .replay import PROFILES
from .report import load

RUNS = ("b0", "b1", "full")


def _aligned(rows, ids, source):
    if [int(row["index"]) for row in rows] != ids:
        raise ValueError(f"Incomplete or misaligned {source} cases")


def _matrix(folder):
    manifests = {p: load(folder / p / "manifest.json") for p in RUNS}
    meta = manifests["full"]
    dataset, ids = meta["dataset"], meta["ids"]
    if dataset not in ("spider", "bird") or not ids or len(set(ids)) != len(ids):
        raise ValueError("Invalid dataset or sample")
    keys = ("dataset", "ids", "questions", "databases", "tables", "model", "local_model", "backend")
    for p, manifest in manifests.items():
        if manifest["profile"] != p or any(manifest.get(k) != meta.get(k) for k in keys):
            raise ValueError("Inconsistent run manifests")
    replay = load(folder / "full" / "replay.json")
    if replay["dataset"] != dataset:
        raise ValueError("Wrong replay dataset")
    _aligned(replay["cases"], ids, "replay")
    records = [{"dataset": dataset, "index": int(i)} for i in ids]
    for p in RUNS:
        run = folder / p
        upstream_file = run / "upstream.json"
        if dataset == "bird" and not upstream_file.exists():
            upstream_file = run / "upstream_ex.json"
        upstream = load(upstream_file)
        if upstream["dataset"] != dataset:
            raise ValueError("Wrong upstream dataset")
        _aligned(upstream["cases"], ids, "upstream")
        with (run / "cases.csv").open(encoding="utf8", newline="") as f:
            rows = list(csv.DictReader(f))
        _aligned(rows, ids, p)
        for record, row, score, saved in zip(
            records, rows, upstream["cases"], replay["cases"], strict=True
        ):
            correct = {"True": True, "False": False, "": None}[row["correct"]]
            if row["db"] != saved["db"] or (p == "full" and correct != saved["full"]):
                raise ValueError("Mismatched replay case")
            record[p] = correct
            record[p + "_upstream"] = int(score["match"])
            record[p + "_valid"] = {"True": True, "False": False}[row["valid"]]
            tokens = [row[k] for k in ("input_tokens", "output_tokens")]
            record[p + "_tokens"] = sum(map(int, tokens)) if all(tokens) else None
            record[p + "_seconds"] = round(float(row["seconds"]), 6)
            if p == "full":
                for k in PROFILES:
                    if saved[k] is not None and type(saved[k]) is not bool:
                        raise ValueError("Invalid replay score")
                    record[k] = saved[k]
    return records


def collect(folders):
    items = [record for folder in folders for record in _matrix(folder)]
    if len({(r["dataset"], r["index"]) for r in items}) != len(items):
        raise ValueError("Duplicate dataset and question index")
    return items


def summarize(items):
    scored = [r for r in items if all(r[k] is not None for k in RUNS)]
    if not scored:
        raise ValueError("No commonly scored questions")

    def effect(before, after):
        return paired([r[before] for r in scored], [r[after] for r in scored])

    profiles = {}
    for p in RUNS:
        tokens = [r[p + "_tokens"] for r in items]
        profiles[p] = {
            "local_ex": mean(r[p] for r in scored),
            "upstream_ex": mean(r[p + "_upstream"] for r in items),
            "valid_rate": mean(r[p + "_valid"] for r in items),
            "mean_tokens": mean(tokens) if None not in tokens else None,
            "mean_seconds": mean(r[p + "_seconds"] for r in items),
        }
    return {
        "total": len(items),
        "scored": len(scored),
        "profiles": profiles,
        "replay": {p: mean(r[p] for r in scored) for p in PROFILES},
        "missed_final": sum(r["any_final"] and not r["full"] for r in scored),
        "full_vs_b1": effect("b1", "full"),
        "full_vs_b0": effect("b0", "full"),
        "full_vs_no_c": effect("no_c", "full"),
        "full_vs_repair_only": effect("repair_only", "full"),
        "full_vs_vote_only": effect("vote_only", "full"),
        "upstream_full_vs_b1": paired(
            [r["b1_upstream"] for r in items], [r["full_upstream"] for r in items]
        ),
        "upstream_full_vs_b0": paired(
            [r["b0_upstream"] for r in items], [r["full_upstream"] for r in items]
        ),
    }


def write_scores(path, items):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(items[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+", help="Matrix folders with b0, b1 and full")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    items = collect(args.folders)
    report = {
        dataset: summarize([r for r in items if r["dataset"] == dataset])
        for dataset in sorted({r["dataset"] for r in items})
    }
    report["pooled"] = summarize(items)
    args.output.mkdir(parents=True, exist_ok=True)
    _dump(args.output / "study.json", report)
    write_scores(args.output / "scores.csv", items)
    print(json.dumps(report["pooled"], indent=2))
