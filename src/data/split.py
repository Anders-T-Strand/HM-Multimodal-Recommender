"""Time-based folds, cold-start status and segment tags.

A fold is defined by its cutoff day: the first day of its 7-day target week.

- `past`: every transaction strictly before the cutoff. Purchase histories, cold-start
  status and customer buckets are built from this, so "new" means never seen before.
- `window`: the last `train_weeks` weeks of `past`. Training examples, popularity counts,
  co-occurrence and ALS use only this.
- `targets`: unique (user, item) pairs bought in [cutoff, cutoff + 7). Only eval code reads these.

Folds: `val` has its cutoff at the start of the second-to-last week. `test` has its cutoff at
the start of the last week, so its window rolls forward to include the validation week.
Hyperparameters are chosen on `val` and reused unchanged on `test`.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import polars as pl

from src.data.preprocess import day_to_date
from src.utils import resolve_path

ITEM_STATUS = ("warm", "dormant", "new")  # sold in window | sold only before window | never sold
USER_SEGMENTS = ("new", "dormant", "1-4", "5+")


@dataclass(frozen=True)
class Fold:
    name: str
    cutoff: int  # first target day (day index)
    train_weeks: int | None  # None = all history
    pool_weeks: int = 12  # candidate pool = items sold in the last pool_weeks weeks + never-sold items

    @property
    def window_start(self) -> int:
        return 0 if self.train_weeks is None else max(0, self.cutoff - 7 * self.train_weeks)

    @property
    def target_end(self) -> int:  # exclusive
        return self.cutoff + 7

    @property
    def tag(self) -> str:
        return f"{self.name}_w{'all' if self.train_weeks is None else self.train_weeks}"

    def describe(self) -> str:
        return (
            f"{self.tag}: window {day_to_date(self.window_start)}..{day_to_date(self.cutoff - 1)}, "
            f"targets {day_to_date(self.cutoff)}..{day_to_date(self.target_end - 1)}"
        )


def make_folds(last_day: int, train_weeks: int | None, pool_weeks: int = 12) -> dict[str, Fold]:
    test_cutoff = last_day - 6
    return {
        "val": Fold("val", test_cutoff - 7, train_weeks, pool_weeks),
        "test": Fold("test", test_cutoff, train_weeks, pool_weeks),
    }


def _count_bucket_labels(edges: list[int]) -> list[str]:
    labels = ["0"]
    bounds = list(edges)
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        labels.append(f"{lo}-{hi - 1}" if hi - 1 > lo else f"{lo}")
    labels.append(f"{bounds[-1]}+")
    return labels


def count_bucket(col: str, edges: list[int]) -> pl.Expr:
    """Bucket a count column with edges like [1, 3, 6, 11] -> 0 | 1-2 | 3-5 | 6-10 | 11+."""
    labels = _count_bucket_labels(edges)
    expr = pl.when(pl.col(col) < edges[0]).then(pl.lit(labels[0]))
    for i in range(len(edges) - 1):
        expr = expr.when(pl.col(col) < edges[i + 1]).then(pl.lit(labels[i + 1]))
    return expr.otherwise(pl.lit(labels[-1]))


def item_stats(past: pl.DataFrame, fold: Fold, n_items: int, seg: dict) -> pl.DataFrame:
    """One row per catalog item, computed only from transactions before the cutoff."""
    window = past.filter(pl.col("day") >= fold.window_start)
    w = window.group_by("item").agg(
        pl.len().cast(pl.Int32).alias("window_count"),
        pl.col("user").n_unique().cast(pl.Int32).alias("window_users"),
    )
    h = past.group_by("item").agg(
        pl.len().cast(pl.Int32).alias("history_count"),
        pl.col("day").max().alias("last_sold_day"),
    )
    df = (
        pl.DataFrame({"item": np.arange(n_items, dtype=np.int32)})
        .join(w, on="item", how="left")
        .join(h, on="item", how="left")
        .with_columns(pl.col("window_count", "window_users", "history_count").fill_null(0))
        .with_columns(
            pl.when(pl.col("window_count") > 0).then(pl.lit("warm"))
            .when(pl.col("history_count") > 0).then(pl.lit("dormant"))
            .otherwise(pl.lit("new"))
            .alias("status")
        )
    )
    # Popularity segments among items sold in the window. Ties broken by item id so the
    # split is deterministic.
    sold = df.filter(pl.col("window_count") > 0).sort(["window_count", "item"], descending=[True, False])
    n = sold.height
    labels = np.full(n, "mid", dtype=object)
    labels[: int(round(seg["head_frac"] * n))] = "head"
    labels[n - int(round(seg["tail_frac"] * n)):] = "tail"
    sold = sold.select("item").with_columns(pl.Series("pop_segment", labels.tolist(), dtype=pl.Utf8))
    df = (
        df.join(sold, on="item", how="left")
        .with_columns(pl.col("pop_segment").fill_null("cold"))
        .with_columns(count_bucket("window_count", seg["item_count_edges"]).alias("count_bucket"))
        # Candidate pool: items sold in the last pool_weeks weeks plus catalog items that have
        # never sold (new arrivals). Fixed by pool_weeks, not by the training window, so the
        # training-data experiment changes only the training data.
        .with_columns(
            ((pl.col("history_count") == 0)
             | (pl.col("last_sold_day") >= fold.cutoff - 7 * fold.pool_weeks)).fill_null(False).alias("in_pool")
        )
    )
    return df.sort("item")


def user_stats(past: pl.DataFrame, fold: Fold, n_users: int, seg: dict) -> pl.DataFrame:
    window = past.filter(pl.col("day") >= fold.window_start)
    w = window.group_by("user").agg(pl.len().cast(pl.Int32).alias("window_count"))
    h = past.group_by("user").agg(pl.len().cast(pl.Int32).alias("history_count"))
    lo, hi = seg["customer_txn_edges"]
    return (
        pl.DataFrame({"user": np.arange(n_users, dtype=np.int32)})
        .join(w, on="user", how="left")
        .join(h, on="user", how="left")
        .with_columns(pl.col("window_count", "history_count").fill_null(0))
        .with_columns(
            pl.when(pl.col("history_count") == 0).then(pl.lit("new"))
            .when(pl.col("window_count") < lo).then(pl.lit("dormant"))
            .when(pl.col("window_count") < hi).then(pl.lit(f"{lo}-{hi - 1}"))
            .otherwise(pl.lit(f"{hi}+"))
            .alias("segment")
        )
        .sort("user")
    )


def targets_for(tx: pl.DataFrame, fold: Fold) -> pl.DataFrame:
    return (
        tx.filter((pl.col("day") >= fold.cutoff) & (pl.col("day") < fold.target_end))
        .select("user", "item")
        .unique()
        .sort(["user", "item"])
    )


def build_fold(tx: pl.DataFrame, fold: Fold, n_items: int, n_users: int, seg: dict) -> dict[str, pl.DataFrame]:
    past = tx.filter(pl.col("day") < fold.cutoff)
    return {
        "items": item_stats(past, fold, n_items, seg),
        "users": user_stats(past, fold, n_users, seg),
        "targets": targets_for(tx, fold),
    }


def fold_dir(cfg: dict, fold: Fold) -> Path:
    return resolve_path(cfg, "processed") / "folds" / fold.tag


def save_fold(cfg: dict, fold: Fold, tables: dict[str, pl.DataFrame]) -> Path:
    d = fold_dir(cfg, fold)
    d.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.write_parquet(d / f"{name}.parquet")
    (d / "fold.json").write_text(json.dumps(asdict(fold), indent=2))
    return d


# --------------------------------------------------------------------------------------
# Loading for downstream code
# --------------------------------------------------------------------------------------


@dataclass
class FoldData:
    """Everything a model may use for one fold, plus the targets kept apart for eval.

    Model and baseline code must only touch `past`, `window`, `items`, `users`,
    `articles` and `customers`. `targets` is for src/eval.
    """

    fold: Fold
    past: pl.DataFrame
    items: pl.DataFrame
    users: pl.DataFrame
    targets: pl.DataFrame
    articles: pl.DataFrame
    customers: pl.DataFrame

    @property
    def window(self) -> pl.DataFrame:
        return self.past.filter(pl.col("day") >= self.fold.window_start)

    @property
    def pool(self) -> np.ndarray:
        return self.items.filter(pl.col("in_pool"))["item"].to_numpy()

    @property
    def eval_users(self) -> np.ndarray:
        return self.targets["user"].unique().sort().to_numpy()


def load_transactions(cfg: dict) -> pl.DataFrame:
    return pl.read_parquet(resolve_path(cfg, "processed") / "transactions.parquet")


def last_day(cfg: dict) -> int:
    meta = json.loads((resolve_path(cfg, "processed") / "meta.json").read_text())
    return int(meta["last_day"])


def get_fold(cfg: dict, name: str, train_weeks: int | None | str = "config") -> Fold:
    weeks = cfg["split"]["train_weeks"] if train_weeks == "config" else train_weeks
    return make_folds(last_day(cfg), weeks, cfg["split"]["pool_weeks"])[name]


def load_fold(cfg: dict, name: str, tx: pl.DataFrame | None = None,
              train_weeks: int | None | str = "config") -> FoldData:
    fold = get_fold(cfg, name, train_weeks)
    d = fold_dir(cfg, fold)
    if not d.exists():
        raise FileNotFoundError(f"{d} missing. Run scripts/build_split.py (with matching split.train_weeks).")
    proc = resolve_path(cfg, "processed")
    tx = load_transactions(cfg) if tx is None else tx
    return FoldData(
        fold=fold,
        past=tx.filter(pl.col("day") < fold.cutoff),
        items=pl.read_parquet(d / "items.parquet"),
        users=pl.read_parquet(d / "users.parquet"),
        targets=pl.read_parquet(d / "targets.parquet"),
        articles=pl.read_parquet(proc / "articles.parquet"),
        customers=pl.read_parquet(proc / "customers.parquet"),
    )
