"""Three-way blend: repurchase head, then ALS and the two-tower interleaved, each at its own best window.

The head size (cap) and the share of two-tower items in the tail (r of every 4 slots) are tuned on
val MAP@12 and reused on test. r = 0 is repurchase + ALS, r = 4 is repurchase + two-tower. A
significant gain at the chosen r > 0 over r = 0 means the two-tower adds value on top of the best
simple system.

    python scripts/run_mix.py --als-weeks 1 --tt-run full_wall --tt-weeks all
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.history import Histories  # noqa: E402
from src.data.split import load_fold, load_transactions  # noqa: E402
from src.eval.metrics import build_context, evaluate, paired_bootstrap  # noqa: E402
from src.eval.runs import fmt_ci, run_dir, save_result  # noqa: E402
from src.features.cache import reference_embedding  # noqa: E402
from src.models import baselines as B  # noqa: E402
from src.models.hybrid import blend, repurchase_lists  # noqa: E402
from src.training.train import load_trained, predict  # noqa: E402
from src.utils import load_config, resolve_path, set_seed, utf8_console  # noqa: E402

CAPS = (0, 2, 4, 6, 8, 10)
RATIOS = (0, 1, 2, 3, 4)
DEPTH = 48


def interleave(a: np.ndarray, b: np.ndarray, r: int, depth: int = DEPTH) -> np.ndarray:
    """Per row, take r items from b for every 4 slots (spread out), the rest from a, skipping duplicates."""
    pattern = {0: "AAAA", 1: "AABA", 2: "ABAB", 3: "BABB", 4: "BBBB"}[r]
    out = np.empty((len(a), depth), dtype=np.int64)
    for i in range(len(a)):
        ia = ib = 0
        seen: dict[int, None] = {}
        k = 0
        while len(seen) < depth and (ia < a.shape[1] or ib < b.shape[1]):
            src = pattern[k % 4]
            k += 1
            if (src == "A" and ia < a.shape[1]) or ib >= b.shape[1]:
                x, ia = int(a[i, ia]), ia + 1
            else:
                x, ib = int(b[i, ib]), ib + 1
            seen.setdefault(x, None)
        out[i] = (list(seen) + [-1] * depth)[:depth]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--als-weeks", type=int, default=1)
    ap.add_argument("--tt-run", default="full_wall")
    ap.add_argument("--tt-weeks", default="26", help="two-tower training window in weeks, or 'all'")
    args = ap.parse_args()
    utf8_console()
    cfg = load_config("base.yaml")
    set_seed(cfg["seed"])
    device = torch.device("cuda")
    tx = load_transactions(cfg)
    ref = reference_embedding(cfg)
    runs = resolve_path(cfg, "runs")
    p_als = json.loads((runs / "baselines" / f"chosen_params_w{args.als_weeks}.json").read_text())
    rep_weeks = json.loads((runs / "baselines" / "chosen_params_w12.json").read_text())["repurchase"]["weeks"]
    best = None
    for fold_name in ("val", "test"):
        fd = load_fold(cfg, fold_name, tx)  # 12-week fold: evaluation context and repurchase head
        hist = Histories.from_past(fd.past, fd.customers.height)
        ctx = build_context(fd, ref, n_boot=cfg["eval"]["bootstrap_resamples"])
        users = ctx.tg.users
        head = repurchase_lists(fd, users, hist, rep_weeks)
        fd_a = load_fold(cfg, fold_name, tx, train_weeks=args.als_weeks)
        als = B.als(fd_a, users, hist, k=DEPTH, half_life=p_als["recency_popularity"]["half_life"], **p_als["als"])
        fd_t = load_fold(cfg, fold_name, tx, train_weeks=None if args.tt_weeks == "all" else int(args.tt_weeks))
        model, mcfg, ghist, profile = load_trained(run_dir(cfg, "two_tower", f"{args.tt_run}_s{cfg['seed']}", fd_t.fold.tag), fd_t, device)
        tt = predict(model, fd_t, ghist, profile, users, mcfg, k=DEPTH, backend="faiss")
        del model, ghist, profile
        gc.collect()
        torch.cuda.empty_cache()
        print(f"=== {fd.fold.describe()}")
        grid = [(c, r) for c in CAPS for r in RATIOS] if fold_name == "val" else [best[1:], (best[1], 0)]
        results = {}
        for cap, r in grid:
            recs = blend(head, interleave(als, tt, r), cap)
            s, pu = evaluate(recs, ctx, with_ci=False)
            results[(cap, r)] = (s, pu, recs)
            if fold_name == "val" and (best is None or s["map"] > best[0]):
                best = (s["map"], cap, r)
        if fold_name == "val":
            for r in RATIOS:
                print(f"  ratio {r}/4 two-tower: best val MAP@12 {max(results[(c, r)][0]['map'] for c in CAPS):.5f}")
            print(f"  chosen cap {best[1]}, ratio {best[2]}/4")
        else:
            (s, pu, recs), (s0, pu0, _) = results[best[1:]], results[(best[1], 0)]
            s, pu = evaluate(recs, ctx, with_ci=True)
            d = paired_bootstrap(pu["map"], pu0["map"])
            s["vs_rep_als_diff"], s["vs_rep_als_lo"], s["vs_rep_als_hi"] = d["diff"], d["lo"], d["hi"]
            save_result(cfg, "hybrid", f"repurchase+als+{args.tt_run}", fd.fold.tag, s, pu, recs,
                        {"cap": best[1], "ratio": best[2], "als_weeks": args.als_weeks, "tt_run": args.tt_run})
            print(f"  >> repurchase + ALS({args.als_weeks}w) + two-tower ({args.tt_run}), cap {best[1]}, ratio {best[2]}/4: "
                  f"MAP@12 {fmt_ci(s, 'map', digits=5)}  R@12 {s['recall']:.4f}")
            print(f"  >> same cap, no two-tower: MAP@12 {s0['map']:.5f}.  Difference {d['diff']:+.5f} "
                  f"[{d['lo']:+.5f}, {d['hi']:+.5f}] significant={d['significant']}")


if __name__ == "__main__":
    main()
