"""Module A. Score columns, then reconnect the chosen tables via foreign keys."""

import re
from contextlib import closing
from threading import Lock

import networkx as nx
import numpy as np
from networkx.algorithms.approximation import steiner_tree
from rank_bm25 import BM25Okapi

from .data import Schema, connect, quote
from .generation import tokens


def normalize(name):
    return "".join(tokens(name)).removesuffix("s")


def infer_edges(conn, s):
    """Conservative candidate blocking avoids all-pairs joins on large text columns."""
    targets = []
    for t, fields in s.tables.items():
        keys = [name for name, col in fields.items() if col.pk]
        if len(keys) == 1:
            targets.append((t, keys[0]))
        for _, idx, unique, _, partial in conn.execute(f"PRAGMA index_list({quote(t)})"):
            if unique and not partial:
                names = [r[2] for r in conn.execute(f"PRAGMA index_info({quote(idx)})")]
                if len(names) == 1 and names[0] in fields:
                    targets.append((t, names[0]))
    declared = {(t, c) for t, c, _, _ in s.edges}
    for t, fields in s.tables.items():
        for c, col in fields.items():
            if col.pk or (t, c) in declared:
                continue
            name = normalize(c)
            possible = []
            for u, d in sorted(set(targets)):
                if t == u or col.dtype.upper() != s.tables[u][d].dtype.upper():
                    continue
                same = name == normalize(u) + normalize(d) or (
                    name == normalize(d) and name not in ("id", "name", "code")
                )
                if same:
                    possible.append((2, u, d))
                    continue
                if not name.endswith(("id", "code")) or name == "id":
                    continue
                # Limit the overlap test to key-like candidates and indexed targets.
                a, b = quote(c), quote(d)
                count, hits = (
                    conn.execute(f"""SELECT count(*),sum(v IN (SELECT {b} FROM {quote(u)}))
                        FROM (SELECT DISTINCT {a} AS v FROM {quote(t)} WHERE {a} IS NOT NULL LIMIT 10001)""").fetchone()
                )
                if 5 <= count <= 10000 and hits / count >= 0.95:
                    possible.append((hits / count, u, d))
            possible.sort(reverse=True)
            if possible and (len(possible) == 1 or possible[0][0] > possible[1][0]):
                _, u, d = possible[0]
                yield (t, c, u, d)


def make_encoder(name):
    if not name:
        return None
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(name, device="cpu")
    # One CPU model is shared by all question workers and database preparation.
    lock = Lock()

    def encode(texts):
        with lock:
            return model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    encode.cache_key = str(name)
    return encode


class Linker:
    def __init__(self, db, s, encoder=None, infer=True):
        self.encoder = encoder
        self.columns = [(t, c) for t, fields in s.tables.items() for c in fields]
        docs = []
        with closing(connect(db)) as conn:
            self.inferred = list(infer_edges(conn, s)) if infer else []
            for t, c in self.columns:
                samples = conn.execute(
                    f"SELECT DISTINCT substr({quote(c)},1,60) FROM {quote(t)} WHERE {quote(c)} IS NOT NULL LIMIT 3"
                )
                values = " ".join(str(r[0]) for r in samples)
                docs.append(f"{t} {c} {s.tables[t][c].description} {values}")
        self.s = Schema(s.tables, s.edges + self.inferred)
        self.bm25 = BM25Okapi([tokens(d) or ["column"] for d in docs])
        self.vectors = encoder(docs) if encoder else None
        self.graph = nx.Graph()
        self.graph.add_nodes_from(s.tables)
        for a, _, b, _ in self.s.edges:
            self.graph.add_edge(a, b, weight=1)

    def select(
        self,
        text,
        matches,
        *,
        top_tables=4,
        top_columns=6,
        small=30,
        paths=True,
        alpha=0.6,
        beta=0.5,
        threshold=0.1,
    ):
        hits = {(m.table, m.column) for m in matches}
        scores = np.maximum(0, self.bm25.get_scores(tokens(text)))
        scores /= max(1e-9, scores.max())
        if self.encoder:
            scores = (1 - alpha) * scores + alpha * (self.vectors @ self.encoder([text])[0])
        scores += np.array([beta if ref in hits else 0.0 for ref in self.columns])
        rank = dict(zip(self.columns, scores))
        tables = self.s.tables
        full = len(scores) <= small or scores.max() < threshold
        if full:
            keep = {t: set(cols) for t, cols in tables.items()}
        else:

            def table_score(t):
                return max(rank[t, c] for c in tables[t])

            keep = {
                t: set(sorted(tables[t], key=lambda c: -rank[t, c])[:top_columns])
                for t in sorted(tables, key=lambda t: -table_score(t))[:top_tables]
            }
            # Evidence can quote a required operand even when its similarity is low.
            quoted = {s.casefold() for s in re.findall(r'[`"]([^`"]+)[`"]', text)}
            words = " " + " ".join(tokens(text)) + " "
            for t, c in self.columns:
                label = " ".join(tokens(c))
                if c.casefold() in quoted:
                    keep.setdefault(t, set()).add(c)
                elif t in keep and len(label) >= 3 and f" {label} " in words:
                    keep[t].add(c)
        joins = []
        if paths:
            for component in nx.connected_components(self.graph):
                terminals = sorted(keep.keys() & component)
                if len(terminals) < 2:
                    continue
                tree = steiner_tree(self.graph.subgraph(component), terminals)
                for t in tree:
                    keep.setdefault(t, set())
                joins.extend(edge for edge in self.s.edges if tree.has_edge(edge[0], edge[2]))
        for a, b, c, d in self.s.edges:
            if a in keep:
                keep[a].add(b)
            if c in keep:
                keep[c].add(d)
        slim = {
            t: {name: col for name, col in tables[t].items() if col.pk or name in cols}
            for t, cols in keep.items()
        }
        return Schema(slim, [e for e in self.s.edges if e[0] in slim and e[2] in slim]), joins
