"""Raw CSVs -> compact parquet with dense integer ids. Run once by scripts/build_split.py.

After this step nothing reads the CSVs again. Customers and articles get dense row ids
(`user`, `item`) sorted by their original ids, so the mapping is deterministic. Dates become
`day`, an Int16 count of days since the first transaction day.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl

from src.data.load import read_articles, read_customers, scan_transactions

EPOCH = date(2018, 9, 20)

# graphical_appearance_name -> visual segment. "patterned" is where the look carries
# information that the text fields do not spell out. "other" is materials and textures
# that are neither clearly plain nor clearly patterned.
PLAIN = {"Solid", "Melange"}
OTHER = {"Denim", "Other structure", "Treatment", "Chambray", "Slub", "Neps", "Unknown"}


def pattern_segment() -> pl.Expr:
    g = pl.col("graphical_appearance_name")
    return (
        pl.when(g.is_in(list(PLAIN))).then(pl.lit("plain"))
        .when(g.is_in(list(OTHER)) | g.is_null()).then(pl.lit("other"))
        .otherwise(pl.lit("patterned"))
        .alias("pattern")
    )


def age_bucket() -> pl.Expr:
    a = pl.col("age")
    return (
        pl.when(a.is_null()).then(pl.lit("unknown"))
        .when(a < 25).then(pl.lit("16-24"))
        .when(a < 35).then(pl.lit("25-34"))
        .when(a < 45).then(pl.lit("35-44"))
        .when(a < 55).then(pl.lit("45-54"))
        .otherwise(pl.lit("55+"))
        .alias("age_bucket")
    )


def preprocess(raw: Path, out: Path) -> dict[str, int]:
    out.mkdir(parents=True, exist_ok=True)

    articles = (
        read_articles(raw)
        .sort("article_id")
        .with_row_index("item")
        .with_columns(pl.col("item").cast(pl.Int32), pattern_segment())
    )
    articles.write_parquet(out / "articles.parquet")

    customers = (
        read_customers(raw)
        .sort("customer_id")
        .with_row_index("user")
        .with_columns(
            pl.col("user").cast(pl.Int32),
            age_bucket(),
            pl.col("club_member_status").fill_null("UNKNOWN"),
            pl.col("fashion_news_frequency").str.to_uppercase().fill_null("UNKNOWN"),
        )
    )
    customers.write_parquet(out / "customers.parquet")

    tx = (
        scan_transactions(raw)
        .join(customers.lazy().select("customer_id", "user"), on="customer_id", how="inner")
        .join(articles.lazy().select("article_id", "item"), on="article_id", how="inner")
        .select(
            (pl.col("t_dat") - pl.lit(EPOCH)).dt.total_days().cast(pl.Int16).alias("day"),
            "user",
            "item",
            "price",
            "sales_channel_id",
        )
        .sort(["user", "day", "item"])
        .collect()
    )
    tx.write_parquet(out / "transactions.parquet")
    return {"articles": articles.height, "customers": customers.height, "transactions": tx.height}


def day_to_date(day: int) -> date:
    from datetime import timedelta

    return EPOCH + timedelta(days=int(day))
