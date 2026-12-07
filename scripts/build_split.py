"""Phase 1: preprocess raw CSVs, then build the val and test folds with segment tags.

    python scripts/build_split.py                      # folds for split.train_weeks from the config
    python scripts/build_split.py --weeks 4 12 26 all  # extra windows for the training-data experiment
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.preprocess import day_to_date, preprocess  # noqa: E402
from src.data.split import build_fold, load_transactions, make_folds, save_fold  # noqa: E402
from src.utils import load_config, resolve_path, set_seed, utf8_console  # noqa: E402


def parse_weeks(values: list[str]) -> list[int | None]:
    return [None if v in ("all", "null", "none") else int(v) for v in values]


def summarize(name: str, tables: dict[str, pl.DataFrame], window_rows: int) -> None:
    items, users, targets = tables["items"], tables["users"], tables["targets"]
    t = targets.join(items.select("item", "status", "pop_segment", "in_pool"), on="item")
    t = t.join(users.select("user", "segment"), on="user")
    n = t.height
    print(f"  window rows {window_rows:,} | target pairs {n:,} | eval users {targets['user'].n_unique():,} "
          f"| pool {int(items['in_pool'].sum()):,} items")
    for col in ("status", "pop_segment", "segment"):
        shares = t.group_by(col).agg(pl.len().alias("n")).sort("n", descending=True)
        print(f"  targets by {col}: " + ", ".join(f"{r[col]} {r['n'] / n:.1%}" for r in shares.iter_rows(named=True)))
    print(f"  targets outside pool: {(~t['in_pool']).sum() / n:.2%}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="base.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--weeks", nargs="*", default=None, help="train windows to build, e.g. 12 26 all")
    ap.add_argument("--force", action="store_true", help="redo the CSV -> parquet step")
    args = ap.parse_args()
    utf8_console()

    cfg = load_config(args.config, args.set)
    set_seed(cfg["seed"])
    raw, proc = resolve_path(cfg, "raw"), resolve_path(cfg, "processed")
    print(f"seed={cfg['seed']}")

    if args.force or not (proc / "transactions.parquet").exists():
        t0 = time.perf_counter()
        counts = preprocess(raw, proc)
        print(f"preprocessed in {time.perf_counter() - t0:.0f}s: {counts}")

    tx = load_transactions(cfg)
    last = int(tx["day"].max())
    (proc / "meta.json").write_text(json.dumps({
        "last_day": last, "last_date": str(day_to_date(last)),
        "n_items": pl.scan_parquet(proc / "articles.parquet").select(pl.len()).collect().item(),
        "n_users": pl.scan_parquet(proc / "customers.parquet").select(pl.len()).collect().item(),
    }, indent=2))
    n_items = json.loads((proc / "meta.json").read_text())["n_items"]
    n_users = json.loads((proc / "meta.json").read_text())["n_users"]

    weeks_list = parse_weeks(args.weeks) if args.weeks else [cfg["split"]["train_weeks"]]
    for weeks in weeks_list:
        for name, fold in make_folds(last, weeks, cfg["split"]["pool_weeks"]).items():
            t0 = time.perf_counter()
            tables = build_fold(tx, fold, n_items, n_users, cfg["segments"])
            out = save_fold(cfg, fold, tables)
            window_rows = tx.filter((pl.col("day") >= fold.window_start) & (pl.col("day") < fold.cutoff)).height
            print(f"\n{fold.describe()}  ({time.perf_counter() - t0:.1f}s) -> {out.relative_to(proc.parent.parent)}")
            summarize(name, tables, window_rows)


if __name__ == "__main__":
    main()
