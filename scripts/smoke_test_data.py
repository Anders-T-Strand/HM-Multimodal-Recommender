"""Phase 0 smoke test: load one transaction, its article, its customer and its image,
then sanity-check the raw files as a whole.

    python scripts/smoke_test_data.py           # full check (scans all 31.8M transactions)
    python scripts/smoke_test_data.py --quick   # first rows and image only
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.load import (  # noqa: E402
    articles_with_images,
    image_path,
    missing_raw_files,
    read_articles,
    read_customers,
    scan_transactions,
)
from src.utils import load_config, resolve_path, set_seed, utf8_console  # noqa: E402

ARTICLE_COLS = ["article_id", "prod_name", "product_type_name", "product_group_name",
                "colour_group_name", "department_name", "index_name", "section_name", "detail_desc"]


def section(title: str) -> None:
    print(f"\n== {title} " + "=" * max(0, 70 - len(title)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="base.yaml")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    ap.add_argument("--quick", action="store_true", help="skip the full transaction scan")
    args = ap.parse_args()
    utf8_console()

    cfg = load_config(args.config, args.set)
    set_seed(cfg["seed"])
    raw = resolve_path(cfg, "raw")
    print(f"seed={cfg['seed']}  raw={raw}")

    missing = missing_raw_files(raw)
    if missing:
        raise SystemExit(f"Missing from {raw}: {', '.join(missing)}. Run scripts/download_data.py first.")

    section("One transaction")
    txn = scan_transactions(raw).head(1).collect()
    print(txn)
    row = txn.row(0, named=True)

    section("Its article")
    articles = read_articles(raw)
    art = articles.filter(pl.col("article_id") == row["article_id"])
    assert art.height == 1, f"article {row['article_id']} not found exactly once in articles.csv"
    for k, v in art.select(ARTICLE_COLS).row(0, named=True).items():
        print(f"  {k:>20}: {v}")

    section("Its customer")
    customers = read_customers(raw)
    cust = customers.filter(pl.col("customer_id") == row["customer_id"])
    assert cust.height == 1, "customer not found exactly once in customers.csv"
    for k, v in cust.row(0, named=True).items():
        print(f"  {k:>22}: {v}")

    section("Its image")
    have_img = articles_with_images(raw)
    aid = row["article_id"]
    if aid not in have_img:
        print(f"  article {aid} has no image, using the first article that does")
        aid = min(have_img)
    path = image_path(raw, aid)
    with Image.open(path) as im:
        im.load()
        print(f"  {path.relative_to(raw)}  size={im.size}  mode={im.mode}  format={im.format}")
        arr = np.asarray(im.convert("RGB"))
    print(f"  as RGB array: shape={arr.shape} dtype={arr.dtype} mean={arr.mean():.1f}")

    section("Catalog and image coverage")
    article_ids = set(articles["article_id"].to_list())
    n_with = len(article_ids & have_img)
    print(f"  articles.csv rows: {articles.height:,}  unique ids: {len(article_ids):,}")
    print(f"  with image: {n_with:,}  without: {len(article_ids) - n_with:,} "
          f"({(len(article_ids) - n_with) / len(article_ids):.2%})")
    if have_img - article_ids:
        print(f"  images with no articles.csv row: {len(have_img - article_ids):,}")
    print(f"  customers.csv rows: {customers.height:,}  missing age: {customers['age'].null_count():,}")

    if args.quick:
        print("\n--quick: skipped the full transaction scan.")
        return

    section("Full transaction scan")
    t0 = time.perf_counter()
    lf = scan_transactions(raw)
    stats = lf.select(
        pl.len().alias("rows"),
        pl.col("t_dat").min().alias("first_day"),
        pl.col("t_dat").max().alias("last_day"),
        pl.col("customer_id").n_unique().alias("customers"),
        pl.col("article_id").n_unique().alias("articles"),
        pl.all().null_count().name.suffix("_nulls"),
    ).collect().row(0, named=True)
    for k, v in stats.items():
        print(f"  {k:>24}: {v:,}" if isinstance(v, int) else f"  {k:>24}: {v}")

    unknown_articles = (
        lf.select(pl.col("article_id").unique())
        .filter(~pl.col("article_id").is_in(list(article_ids)))
        .collect().height
    )
    unknown_customers = (
        lf.select(pl.col("customer_id").unique())
        .join(customers.lazy().select("customer_id"), on="customer_id", how="anti")
        .collect().height
    )
    print(f"  transaction articles missing from articles.csv: {unknown_articles:,}")
    print(f"  transaction customers missing from customers.csv: {unknown_customers:,}")

    last = stats["last_day"]
    test_start = last - timedelta(days=6)
    print(f"  final 7-day block (the test week): {test_start} .. {last} (ends on a {last:%A})")
    print(f"  scan took {time.perf_counter() - t0:.1f}s")

    assert unknown_articles == 0 and unknown_customers == 0, "referential integrity check failed"
    print("\nSmoke test passed.")


if __name__ == "__main__":
    main()
