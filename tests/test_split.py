"""Unit tests for fold construction on a tiny synthetic transaction log."""
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from src.data.split import Fold, build_fold, count_bucket, make_folds

SEG = {"head_frac": 0.2, "tail_frac": 0.5, "customer_txn_edges": [1, 5], "item_count_edges": [1, 3, 6, 11]}


def make_tx() -> pl.DataFrame:
    rows = [
        # (day, user, item)
        (0, 0, 0), (1, 0, 1), (50, 0, 2),          # user 0: old history + one in window
        (40, 1, 0), (41, 1, 0), (42, 1, 3),        # user 1: active in window
        (2, 2, 4),                                 # user 2: dormant, item 4 dormant
        (56, 0, 5), (57, 3, 0),                    # target week of the val fold (cutoff 56)
        (63, 1, 6),                                # target week of the test fold (cutoff 63)
    ]
    return pl.DataFrame(rows, schema={"day": pl.Int16, "user": pl.Int32, "item": pl.Int32}, orient="row")


def test_make_folds_are_adjacent():
    folds = make_folds(last_day=69, train_weeks=4)
    assert folds["test"].cutoff == 63
    assert folds["val"].cutoff + 7 == folds["test"].cutoff
    assert folds["val"].window_start == 56 - 28


def test_features_ignore_future_rows():
    tx = make_tx()
    fold = Fold("val", 56, 4, pool_weeks=4)
    full = build_fold(tx, fold, n_items=7, n_users=4, seg=SEG)
    cut = build_fold(tx.filter(pl.col("day") < 56), fold, n_items=7, n_users=4, seg=SEG)
    assert_frame_equal(full["items"], cut["items"])
    assert_frame_equal(full["users"], cut["users"])


def test_status_and_segments():
    tx = make_tx()
    t = build_fold(tx, Fold("val", 56, 4, pool_weeks=4), n_items=7, n_users=4, seg=SEG)
    items = {r["item"]: r for r in t["items"].iter_rows(named=True)}
    assert items[0]["status"] == "warm" and items[0]["window_count"] == 2
    assert items[4]["status"] == "dormant" and not items[4]["in_pool"]
    assert items[5]["status"] == "new" and items[5]["in_pool"]  # first sold in the target week
    assert items[1]["status"] == "dormant"
    users = {r["user"]: r["segment"] for r in t["users"].iter_rows(named=True)}
    assert users == {0: "1-4", 1: "1-4", 2: "dormant", 3: "new"}
    assert t["targets"].rows() == [(0, 5), (3, 0)]


@pytest.mark.parametrize("count,label", [(0, "0"), (1, "1-2"), (2, "1-2"), (3, "3-5"), (10, "6-10"), (11, "11+")])
def test_count_bucket(count, label):
    df = pl.DataFrame({"c": [count]}).with_columns(count_bucket("c", [1, 3, 6, 11]).alias("b"))
    assert df["b"][0] == label
