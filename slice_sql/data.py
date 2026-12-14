"""Dataset boundaries. Only Task, never Case, is passed to inference."""

import csv
import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Task:
    db: Path
    question: str
    evidence: str = ""


@dataclass(frozen=True)
class Case:
    index: int
    db_id: str
    task: Task
    gold: str
    difficulty: str


def load_cases(file: Path, root: Path, dataset: str):
    if dataset not in ("spider", "bird"):
        raise ValueError("Choose spider or bird")
    for i, row in enumerate(json.loads(file.read_text(encoding="utf-8-sig"))):
        name = row["db_id"]
        db = (root / name / f"{name}.sqlite").resolve()
        if not db.is_relative_to(root.resolve()) or not db.is_file():
            raise FileNotFoundError(db)
        evidence = row.get("evidence") or "" if dataset == "bird" else ""
        task = Task(db, row["question"], evidence)
        yield Case(
            i,
            name,
            task,
            row["SQL" if dataset == "bird" else "query"],
            row.get("difficulty", "unknown"),
        )


def connect(db: Path):
    conn = sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True, timeout=1)
    conn.text_factory = lambda b: b.decode("utf-8", "replace")
    conn.execute("PRAGMA query_only=ON")
    conn.execute("PRAGMA trusted_schema=OFF")
    return conn


def quote(name):
    return '"' + name.replace('"', '""') + '"'


@dataclass(frozen=True)
class Column:
    dtype: str
    pk: int
    description: str = ""


Edge = tuple[str, str, str, str]


@dataclass
class Schema:
    tables: dict[str, dict[str, Column]]
    edges: list[Edge]


def descriptions(file: Path):
    if not file.exists():
        return {}
    with file.open(encoding="utf-8-sig", errors="replace", newline="") as f:
        return {
            row["original_column_name"].strip().casefold(): " ".join(
                (row.get("column_description") or "").split()
            )
            for row in csv.DictReader(f)
            if row.get("original_column_name")
        }


def schema(db: Path, metadata: dict | None = None):
    tables = {}
    edges = []
    with closing(connect(db)) as conn:
        for (t,) in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ):
            desc = (
                descriptions(db.parent / "database_description" / (t + ".csv"))
                if Path(t).name == t
                else {}
            )
            tables[t] = {
                name: Column(dtype, pk, desc.get(name.casefold(), ""))
                for _, name, dtype, _, _, pk in conn.execute(f"PRAGMA table_info({quote(t)})")
            }
        names = {t.casefold(): t for t in tables}
        for t, fields in tables.items():
            for _, seq, to, src, dst, *_ in conn.execute(f"PRAGMA foreign_key_list({quote(t)})"):
                target = names.get(to.casefold())
                if not target:
                    continue
                keys = [name for name, col in tables[target].items() if col.pk == seq + 1]
                if dst is None and keys:
                    dst = keys[0]
                if dst:
                    dest = next((k for k in tables[target] if k.casefold() == dst.casefold()), None)
                    if dest and src in fields:
                        edges.append((t, src, target, dest))
    if metadata:
        columns = metadata["column_names_original"]

        def ref(i):
            table, name = columns[i]
            return metadata["table_names_original"][table], name

        for a, b in metadata.get("foreign_keys", []):
            t, c, u, d = *ref(a), *ref(b)
            if c in tables.get(t, {}) and d in tables.get(u, {}):
                edges.append((t, c, u, d))
        for i, (_, label) in enumerate(metadata.get("column_names", [])):
            if columns[i][0] < 0:
                continue
            t, c = ref(i)
            if c in tables.get(t, {}):
                col = tables[t][c]
                if not col.description:
                    tables[t][c] = Column(col.dtype, col.pk, label)
    return Schema(tables, list(dict.fromkeys(edges)))
