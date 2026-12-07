"""Phase 3: tune baselines on the val fold, then evaluate them once on the test fold.

    python scripts/run_baselines.py
    python scripts/run_baselines.py --set split.train_weeks=26 --only als   # other windows / subsets
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.history import Histories  # noqa: E402
from src.data.split import load_fold, load_transactions  # noqa: E402
from src.eval.metrics import build_context, evaluate  # noqa: E402
from src.eval.runs import fmt_ci, save_result  # noqa: E402
from src.features.cache import reference_embedding  # noqa: E402
from src.models import baselines as B  # noqa: E402
from src.utils import load_config, resolve_path, set_seed, utf8_console  # noqa: E402

# Small grids, tuned on val MAP@12 only.
GRIDS = {
    "popularity": [{}],
    "recency_popularity": [{"half_life": h} for h in (1, 3, 7, 14, 28)],
    "repurchase": [{"weeks": w} for w in (1, 2, 4, 8, 12)],
    "cooccurrence": [{"history_len": 20, "neighbors": 50}],
    "als": [{"factors": f, "regularization": r, "alpha": a}
            for f, r, a in ((64, 0.05, 10.0), (128, 0.05, 10.0), (256, 0.1, 10.0), (128, 0.05, 40.0))],
    "content_knn": [{}],
}


def run(name: str, fd, users, hist, ref, params: dict, best_half_life: float) -> np.ndarray:
    p = dict(params)
    if name not in ("popularity", "recency_popularity"):
        p.setdefault("half_life", best_half_life)
    if name == "popularity":
        return B.popularity(fd, users)
    if name == "recency_popularity":
        return B.recency_popularity(fd, users, **p)
    if name == "content_knn":
        return B.content_knn(fd, users, hist, ref, **p)
    return getattr(B, name)(fd, users, hist, **p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="base.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--only", nargs="*", default=list(GRIDS))
    args = ap.parse_args()
    utf8_console()
    cfg = load_config(args.config, args.set)
    set_seed(cfg["seed"])
    tx = load_transactions(cfg)
    ref = reference_embedding(cfg)
    n_users = int(json.loads((resolve_path(cfg, "processed") / "meta.json").read_text())["n_users"])

    chosen_path = resolve_path(cfg, "runs") / "baselines" / f"chosen_params_w{cfg['split']['train_weeks']}.json"
    chosen = json.loads(chosen_path.read_text()) if chosen_path.exists() else {}

    for fold_name in ("val", "test"):
        fd = load_fold(cfg, fold_name, tx)
        hist = Histories.from_past(fd.past, n_users)
        ctx = build_context(fd, ref, k=cfg["eval"]["k"], n_boot=cfg["eval"]["bootstrap_resamples"])
        users = ctx.tg.users
        print(f"\n=== {fd.fold.describe()} | {len(users):,} eval users | pool {len(ctx.pool):,}")
        hl = chosen.get("recency_popularity", {}).get("half_life", 7.0)
        for name in [n for n in GRIDS if n in args.only]:
            grid = GRIDS[name] if fold_name == "val" else [chosen[name]]
            best = None
            for params in grid:
                t0 = time.perf_counter()
                recs = run(name, fd, users, hist, ref, params, hl)
                summary, pu = evaluate(recs, ctx, with_ci=(fold_name == "test" or len(grid) == 1))
                print(f"  {name:<20} {json.dumps(params):<55} MAP@12 {summary['map']:.5f}  "
                      f"R@12 {summary['recall']:.4f}  cov {summary['coverage']:.3f}  ({time.perf_counter() - t0:.0f}s)")
                if best is None or summary["map"] > best[0]["map"]:
                    best = (summary, pu, recs, params)
            summary, pu, recs, params = best
            if fold_name == "val":
                chosen[name] = params
                if name == "recency_popularity":
                    hl = params["half_life"]
                if len(grid) > 1:  # recompute CIs for the chosen setting
                    summary, pu = evaluate(recs, ctx, with_ci=True)
            save_result(cfg, "baselines", name, fd.fold.tag, summary, pu, recs, params)
        if fold_name == "val":
            chosen_path.parent.mkdir(parents=True, exist_ok=True)
            chosen_path.write_text(json.dumps(chosen, indent=1))

        print(f"\n  {'model':<20} {'MAP@12 [95% CI]':<30} {'Recall@12':<8} {'NDCG@12':<8} {'cov':<6} "
              f"{'ILD':<6} {'nov':<6} {'tailR':<7} {'newItemR':<8} {'newUserMAP':<8}")
        for name in [n for n in GRIDS if n in args.only]:
            m = json.loads((resolve_path(cfg, "runs") / "baselines" / name / fd.fold.tag / "metrics.json").read_text())
            print(f"  {name:<20} {fmt_ci(m, 'map', digits=5):<30} {m['recall']:.4f}   {m['ndcg']:.4f}   "
                  f"{m['coverage']:.3f}  {m['ild']:.3f}  {m['novelty']:.2f}  {m['recall@pop:tail']:.4f}  "
                  f"{m['recall@status:new']:.4f}   {m['map@user:new']:.5f}")


if __name__ == "__main__":
    main()
