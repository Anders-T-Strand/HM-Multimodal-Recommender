"""Command-line inference: top-k recommendations for one customer from a trained two-tower run.

    python scripts/recommend.py --customer 12345 --model full
    python scripts/recommend.py --customer <64-char customer_id> --model content --k 12
    python scripts/recommend.py --random --model full id_only

Recommendations use data up to 2020-09-15 (the test fold) and are marked when the customer
actually bought the item in the week of 2020-09-16.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.inference import Recommender  # noqa: E402
from src.utils import load_config, utf8_console  # noqa: E402


def describe(rec: Recommender, item: int) -> str:
    a = rec.article(item)
    return f"{a['article_id']:010d}  {a['prod_name'][:28]:<28} {a['colour_group_name'][:14]:<14} {a['product_type_name']}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--customer", help="user index or 64-char customer_id")
    ap.add_argument("--random", action="store_true", help="pick a random customer who bought something next week")
    ap.add_argument("--model", nargs="+", default=["full"])
    ap.add_argument("--k", type=int, default=12)
    args = ap.parse_args()
    utf8_console()
    cfg = load_config("base.yaml")
    rec = Recommender(cfg, args.model)
    if not rec.models:
        raise SystemExit("No trained runs found. Train first with scripts/train.py.")
    user = int(np.random.default_rng().choice(rec.eval_users)) if args.random else rec.user_index(args.customer)
    bought = rec.bought_next_week(user)
    print(f"customer {user} ({rec.customers['customer_id'][user][:12]}...), segment: {rec.segment(user)}")
    print("\nrecent purchases (newest first):")
    for it in rec.history(user, 10):
        print("   ", describe(rec, it))
    for m in args.model:
        if m not in rec.models:
            print(f"\n[{m}] not trained")
            continue
        print(f"\n[{m}] top {args.k}  (* = bought in the following week)")
        for it, score in rec.recommend(user, m, args.k):
            print(f"  {'*' if it in bought else ' '} {score:6.3f}  {describe(rec, it)}")
    print(f"\nactually bought in the following week: {len(bought)} item(s)")


if __name__ == "__main__":
    main()
