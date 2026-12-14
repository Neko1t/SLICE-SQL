import numpy as np

from slice_sql.data import schema
from slice_sql.values import ValueIndex


class Encoder:
    cache_key = "tiny_test_v1"

    def __init__(self):
        self.calls = []

    def __call__(self, texts):
        self.calls.append(texts)
        return np.array([[1.0, 0.0] if t in ("HK", "fragrant") else [0.0, 1.0] for t in texts])


def test_low_cardinality_semantic_vectors_persist(db, tmp_path):
    enc = Encoder()
    idx = ValueIndex(db, schema(db), tmp_path / "index", enc)
    assert "HK" in [m.value for m in idx.search("fragrant")]
    enc.calls.clear()
    idx = ValueIndex(db, schema(db), tmp_path / "index", enc)
    assert "HK" in [m.value for m in idx.search("fragrant")]
    assert enc.calls == [["fragrant"]]
    enc.cache_key = "tiny_test_v2"
    ValueIndex(db, schema(db), tmp_path / "index", enc)
    assert len(enc.calls) == 2
