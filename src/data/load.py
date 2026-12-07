"""Raw H&M file access: typed readers for the three CSVs and article image paths.

article_id is kept as Int32 everywhere. The CSVs store it zero-padded to 10 digits,
which only matters for image paths, so `image_path` re-pads it.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

TRANSACTIONS = "transactions_train.csv"
ARTICLES = "articles.csv"
CUSTOMERS = "customers.csv"
IMAGES_DIR = "images"
REQUIRED_FILES = (TRANSACTIONS, ARTICLES, CUSTOMERS)

TRANSACTION_SCHEMA = {
    "t_dat": pl.Date,
    "customer_id": pl.Utf8,
    "article_id": pl.Int32,
    "price": pl.Float32,
    "sales_channel_id": pl.Int8,
}

# Read every articles.csv column as text, then cast the numeric ones. Integer-looking
# code columns (e.g. product_type_no) are IDs, not quantities, so text is the safe default.
ARTICLE_INT_COLS = ("article_id", "product_code")


def missing_raw_files(raw: Path) -> list[str]:
    names = [f for f in REQUIRED_FILES if not (raw / f).is_file()]
    if not (raw / IMAGES_DIR).is_dir():
        names.append(IMAGES_DIR + "/")
    return names


def scan_transactions(raw: Path) -> pl.LazyFrame:
    return pl.scan_csv(raw / TRANSACTIONS, schema_overrides=TRANSACTION_SCHEMA)


def read_articles(raw: Path) -> pl.DataFrame:
    df = pl.read_csv(raw / ARTICLES, infer_schema=False)
    return df.with_columns([pl.col(c).cast(pl.Int32) for c in ARTICLE_INT_COLS])


def read_customers(raw: Path) -> pl.DataFrame:
    return pl.read_csv(
        raw / CUSTOMERS,
        schema_overrides={"customer_id": pl.Utf8, "postal_code": pl.Utf8, "age": pl.Float32,
                          "FN": pl.Float32, "Active": pl.Float32},
    )


def image_path(raw: Path, article_id: int) -> Path:
    aid = f"{int(article_id):010d}"
    return raw / IMAGES_DIR / aid[:3] / f"{aid}.jpg"


def articles_with_images(raw: Path) -> set[int]:
    """Article IDs that have a JPG on disk. One directory walk, no per-article stat calls."""
    return {int(p.stem) for p in (raw / IMAGES_DIR).glob("*/*.jpg")}
