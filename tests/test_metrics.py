"""Metric checks against hand-computed values."""
import numpy as np
import polars as pl
import pytest

from src.eval.metrics import Targets, per_user_accuracy, segment_recall
from src.retrieval.index import fill


def targets() -> Targets:
    t = pl.DataFrame({"user": [0, 0, 0, 2], "item": [5, 7, 9, 1]})
    return Targets.from_frame(t, n_items=10)


def test_hits_and_map():
    tg = targets()
    assert tg.users.tolist() == [0, 2]
    recs = np.array([[5, 1, 7, -1], [3, 1, 2, 4]])
    hits = tg.hits(recs)
    assert hits.tolist() == [[True, False, True, False], [False, True, False, False]]
    m = per_user_accuracy(hits, tg.n_rel, k=4)
    # user 0: P@1 = 1, P@3 = 2/3, divided by min(3, 4) = 3
    assert m["map"][0] == pytest.approx((1 + 2 / 3) / 3)
    assert m["map"][1] == pytest.approx(0.5)
    assert m["recall"].tolist() == pytest.approx([2 / 3, 1.0])
    idcg0 = 1 + 1 / np.log2(3) + 1 / np.log2(4)
    assert m["ndcg"][0] == pytest.approx((1 + 1 / np.log2(4)) / idcg0)
    assert m["ndcg"][1] == pytest.approx((1 / np.log2(3)) / 1.0)


def test_segment_recall():
    tg = targets()
    recs = np.array([[5, 1, 7, -1], [3, 1, 2, 4]])
    mask = np.zeros(10, dtype=bool)
    mask[[7, 9]] = True  # user 0 has two targets in the segment, user 2 has none
    r, sel = segment_recall(tg.hits(recs), recs, tg, mask)
    assert sel.tolist() == [0]
    assert r.tolist() == [0.5]


def test_fill_dedupes_and_pads():
    out = fill([[3, 3, 1], []], fallback=np.array([1, 2, 4, 5, 6]), k=4)
    assert out.tolist() == [[3, 1, 2, 4], [1, 2, 4, 5]]
