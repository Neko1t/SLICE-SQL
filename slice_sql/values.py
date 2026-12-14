"""Module B. Persist FTS5 and MinHash bands in a separate SQLite file, never pickle."""

import re
import sqlite3
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import numpy as np
from datasketch import MinHash, MinHashLSH
from rapidfuzz.distance import Levenshtein

from .data import connect, quote
from .generation import tokens


@dataclass(frozen=True)
class Match:
    table: str
    column: str
    value: str
    key: str
    score: float


STOP = {
    "what",
    "which",
    "who",
    "why",
    "is",
    "was",
    "does",
    "are",
    "did",
    "do",
    "the",
    "of",
    "an",
    "a",
    "and",
    "how",
    "many",
    "for",
    "in",
    "from",
    "at",
    "list",
    "give",
    "show",
    "me",
    "all",
    "to",
    "by",
    "with",
    "on",
    "have",
    "has",
    "had",
}
LSH = MinHashLSH(threshold=0.5, num_perm=128)
BASE = MinHash(num_perm=128)


def bands(text):
    m = BASE.copy()
    m.update_batch([text[i : i + 3].encode() for i in range(max(1, len(text) - 2))])
    h = m.hashvalues
    for i in range(LSH.b):
        yield bytes([i]) + h[i * LSH.r : (i + 1) * LSH.r].astype("<u4").tobytes()


def keywords(question, extra):
    words = tokens(question)[:100]
    chunks = [
        " ".join(words[i : i + n])
        for n in (3, 2, 1)
        for i in range(len(words) - n + 1)
        if not STOP.intersection(words[i : i + n])
    ]
    quoted = re.findall(r"""["']([^"']+)["']""", question)
    dates = re.findall(r"\b\d+(?:[-./]\d+)+\b", question)
    return list(dict.fromkeys(k for k in (*extra, *quoted, *dates, *chunks) if k.strip()))[:80]


def _build(db, s, file):
    with closing(connect(db)) as source, closing(sqlite3.connect(file)) as out:
        out.executescript("""
        CREATE VIRTUAL TABLE terms USING fts5(value, t UNINDEXED, c UNINDEXED);
        CREATE TABLE bands(hash BLOB, id INTEGER);
        CREATE TABLE small(id INTEGER PRIMARY KEY);
        """)
        for t, fields in s.tables.items():
            for c, col in fields.items():
                if col.dtype and not re.search("CHAR|TEXT|CLOB", col.dtype, re.IGNORECASE):
                    continue
                name = quote(c)
                sql = f"SELECT DISTINCT {name} FROM {quote(t)} WHERE typeof({name})='text' AND length({name}) BETWEEN 1 AND 256 LIMIT 100000"
                values = [r[0] for r in source.execute(sql)]
                if not values or sum(map(len, values)) > 80 * len(values):
                    continue
                if len(values) > 200 and (col.pk or re.search(r"(^|_)id$|code$", c, re.IGNORECASE)):
                    continue
                for value in values:
                    text = " ".join(tokens(value))
                    if not text:
                        continue
                    idx = out.execute("INSERT INTO terms VALUES (?,?,?)", (value, t, c)).lastrowid
                    out.executemany(
                        "INSERT INTO bands VALUES (?,?)", ((b, idx) for b in bands(text))
                    )
                    if len(values) <= 200:
                        out.execute("INSERT INTO small VALUES (?)", (idx,))
        out.execute("CREATE INDEX lookup ON bands(hash)")
        out.commit()


class ValueIndex:
    def __init__(self, db, s, cache: Path, encoder=None):
        cache.mkdir(exist_ok=True, parents=True)
        stamp = [
            (f.stat().st_size, f.stat().st_mtime_ns)
            for f in (db, Path(str(db) + "-wal"))
            if f.exists()
        ]
        key = sha256(f"v1:{db.resolve()}:{stamp}:{LSH.b}:{LSH.r}".encode()).hexdigest()
        self.file = cache / (key + ".sqlite")
        self.reused = self.file.exists()
        if not self.reused:
            tmp = cache / (uuid4().hex + ".tmp")
            try:
                _build(db, s, tmp)
                tmp.replace(self.file)
            finally:
                tmp.unlink(missing_ok=True)
        self.encoder = encoder
        self.small = []
        if encoder:
            with closing(connect(self.file)) as conn:
                self.small = conn.execute(
                    "SELECT t,c,value FROM terms JOIN small ON small.id=terms.rowid ORDER BY terms.rowid"
                ).fetchall()
            if self.small:
                values = [v for _, _, v in self.small]
                model_key = getattr(encoder, "cache_key", None)
                signature = sha256(repr((model_key, values)).encode()).hexdigest()
                path = cache / (signature + ".npy")
                if model_key and path.is_file():
                    self.vectors = np.load(path, allow_pickle=False)
                else:
                    self.vectors = encoder(values)
                    if model_key:
                        tmp = cache / (uuid4().hex + ".npy")
                        np.save(tmp, self.vectors, allow_pickle=False)
                        tmp.replace(path)

    def search(self, question, extra=(), max_per_column=3):
        keys = keywords(question, extra)
        hits = {}
        if not keys:
            return []
        semantic = self.encoder(keys) @ self.vectors.T if self.small else None
        with closing(connect(self.file)) as conn:
            for pos, key in enumerate(keys):
                words = tokens(key)
                if not words:
                    continue
                norm = " ".join(words)
                short = "".join(w[0] for w in words).upper() if len(words) > 1 else ""
                gender = {"female": "F", "male": "M"}.get(norm, "")
                query = " OR ".join(f'"{w}"' for w in words + [short, gender] if w)
                candidates = set(
                    conn.execute(
                        "SELECT t,c,value FROM terms WHERE terms MATCH ? ORDER BY rank LIMIT 10",
                        (query,),
                    )
                )
                hashes = list(bands(norm))
                marks = ",".join("?" for _ in hashes)
                candidates.update(
                    conn.execute(
                        f"SELECT t,c,value FROM terms WHERE rowid IN (SELECT id FROM bands WHERE hash IN ({marks}) GROUP BY id ORDER BY count(*) DESC LIMIT 30)",
                        hashes,
                    )
                )
                sims = {}
                if semantic is not None:
                    sims = {
                        self.small[i]: float(semantic[pos, i])
                        for i in semantic[pos].argsort()[-10:]
                    }
                    candidates.update(sims)
                for t, c, v in candidates:
                    stored = " ".join(tokens(v))
                    score = Levenshtein.normalized_similarity(norm, stored)
                    if (short and v == short) or (
                        gender and v.upper() == gender and re.search("gender|sex", c, re.IGNORECASE)
                    ):
                        score = 0.99
                    sim = sims.get((t, c, v), 0)
                    if score < 0.8 and sim < 0.82:
                        continue
                    if sim:
                        score = 0.75 * max(score, sim) + 0.25 * sim
                    ref = (t, c, v)
                    if ref not in hits or hits[ref].score < score:
                        hits[ref] = Match(t, c, v, key, score)
        result = []
        counts = Counter()
        for hit in sorted(hits.values(), key=lambda h: (-h.score, h.table, h.column, h.value)):
            ref = hit.table, hit.column
            if counts[ref] < max_per_column:
                result.append(hit)
                counts[ref] += 1
        return result[:15]
