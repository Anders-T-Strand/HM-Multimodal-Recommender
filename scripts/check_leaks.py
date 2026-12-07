"""Leak check for every built fold. Fails loudly if any feature could have seen the future.

Checks, per fold:
1. Item and user tables are identical whether they are built from all transactions or from
   transactions truncated at the cutoff. So no segment, count, status or pool flag depends on
   data at or after the cutoff.
2. Targets are exactly the unique pairs bought in [cutoff, cutoff + 7).
3. FoldData.past ends before the cutoff and FoldData.window starts at the window start.
4. The val target week is the 7 days right before the test cutoff, and the two target weeks
   do not overlap.

    python scripts/check_leaks.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl
from polars.testing import assert_frame_equal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.split import Fold, build_fold, load_fold, load_transactions  # noqa: E402
from src.utils import load_config, resolve_path, utf8_console  # noqa: E402


def built_folds(cfg: dict) -> list[str]:
    root = resolve_path(cfg, "processed") / "folds"
    return sorted(p.name for p in root.iterdir() if (p / "fold.json").exists())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="base.yaml")
    args = ap.parse_args()
    utf8_console()
    cfg = load_config(args.config)
    tx = load_transactions(cfg)
    arts =pl.read_parquet(resolve_path(cfg, "processed") / "articles.parquet")
    custs = pl.read_parquet(resolve_path(cfg, "processed") / "customers.parquet")
    n_items, n_users = arts.height, custs.height

    tags = built_folds(cfg)
    cutoffs = {}
    for tag in tags:
        name, w = tag.split("_w")
        weeks = None if w == "all" else int(w)
        fd = load_fold(cfg, name, tx, train_weeks=weeks)
        fold: Fold = fd.fold
        cutoffs[tag] = fold.cutoff

        full = build_fold(tx, fold, n_items, n_users, cfg["segments"])
        truncated = build_fold(tx.filter(pl.col("day") < fold.cutoff), fold, n_items, n_users, cfg["segments"])
        for key in ("items", "users"):
            assert_frame_equal(full[key], truncated[key])
            assert_frame_equal(full[key], getattr(fd, key))

        expected_targets = (
            tx.filter((pl.col("day") >= fold.cutoff) & (pl.col("day") < fold.cutoff + 7))
            .select("user", "item").unique().sort(["user", "item"])
        )
        assert_frame_equal(fd.targets, expected_targets)
        assert int(fd.past["day"].max()) < fold.cutoff
        assert int(fd.window["day"].min()) >= fold.window_start
        assert int(fd.window["day"].max()) < fold.cutoff
        print(f"ok  {fold.describe()}")

    for tag, cut in cutoffs.items():
        if tag.startswith("val"):
            test_cut = cutoffs[tag.replace("val", "test", 1)]
            assert cut + 7 == test_cut, "val week must end right where the test week starts"
    print("\nLeak check passed for", len(tags), "folds.")


if __name__ == "__main__":
    main()
