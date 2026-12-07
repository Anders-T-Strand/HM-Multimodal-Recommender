"""Hybrid experiment: the user's recent purchases take the first `cap` slots, a model fills the rest.

`cap` is tuned per model on val MAP@12 from {0, 2, 4, 6, 8, 10, 12} and reused on test. cap = 0 is
the pure model. Recency popularity as the filler with cap = 12 is the repurchase baseline. So
the question is what each model adds once repurchase is already taken care of.

    python scripts/run_hybrid.py --models full id_only content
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
from src.eval.metrics import build_context, evaluate  # noqa: E402
from src.eval.runs import fmt_ci, run_dir, save_result  # noqa: E402
from src.features.cache import reference_embedding  # noqa: E402
from src.models import baselines as B  # noqa: E402
from src.models.hybrid import blend, repurchase_lists  # noqa: E402
from src.training.train import load_trained, predict  # noqa: E402
from src.utils import load_config, resolve_path, set_seed, utf8_console  # noqa: E402

CAPS = (0, 2, 4, 6, 8, 10, 12)
DEPTH = 48  # how far down each model's ranking the blend may reach


def ranked(source: str, fd, users, hist, chosen: dict, cfg: dict, device) -> np.ndarray:
    hl = chosen["recency_popularity"]["half_life"]
    if source == "recency_popularity":
        return np.tile(B.popularity_ranking(fd, hl)[:DEPTH], (len(users), 1))
    if source == "als":
        p = {k: v for k, v in chosen["als"].items()}
        return B.als(fd, users, hist, k=DEPTH, half_life=hl, **p)
    if source == "cooccurrence":
        return B.cooccurrence(fd, users, hist, k=DEPTH, half_life=hl, **chosen["cooccurrence"])
    d = run_dir(cfg, "two_tower", f"{source}_s{cfg['seed']}", fd.fold.tag)
    model, mcfg, ghist, profile = load_trained(d, fd, device)
    recs = predict(model, fd, ghist, profile, users, mcfg, k=DEPTH, backend="faiss")
    del model, ghist, profile
    gc.collect()
    torch.cuda.empty_cache()
    return recs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="base.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. split.train_weeks=1")
    ap.add_argument("--models", nargs="*", default=["recency_popularity", "cooccurrence", "als", "full"])
    args = ap.parse_args()
    utf8_console()
    cfg = load_config(args.config, args.set)
    set_seed(cfg["seed"])
    device = torch.device("cuda")
    tx = load_transactions(cfg)
    ref = reference_embedding(cfg)
    chosen = json.loads((resolve_path(cfg, "runs") / "baselines" / f"chosen_params_w{cfg['split']['train_weeks']}.json").read_text())
    weeks = chosen["repurchase"]["weeks"]
    best_cap: dict[str, int] = {}

    for fold_name in ("val", "test"):
        fd = load_fold(cfg, fold_name, tx)
        hist = Histories.from_past(fd.past, fd.customers.height)
        ctx = build_context(fd, ref, n_boot=cfg["eval"]["bootstrap_resamples"])
        users = ctx.tg.users
        head = repurchase_lists(fd, users, hist, weeks)
        print(f"\n=== {fd.fold.describe()}")
        for src in args.models:
            rk = ranked(src, fd, users, hist, chosen, cfg, device)
            caps = CAPS if fold_name == "val" else (best_cap[src],)
            best = None
            for cap in caps:
                recs = blend(head, rk, cap)
                s, pu = evaluate(recs, ctx, with_ci=False)
                if fold_name == "val":
                    print(f"  repurchase[{cap:>2}] + {src:<20} MAP@12 {s['map']:.5f}  cov {s['coverage']:.3f}")
                if best is None or s["map"] > best[0]["map"]:
                    best = (s, recs, cap)
            _, recs, cap = best
            best_cap[src] = cap
            s, pu = evaluate(recs, ctx, with_ci=True)
            save_result(cfg, "hybrid", f"repurchase+{src}", fd.fold.tag, s, pu, recs,
                        {"cap": cap, "repurchase_weeks": weeks, "source": src})
            print(f"  >> repurchase+{src:<20} cap {cap:>2}  MAP@12 {fmt_ci(s, 'map', digits=5)}  "
                  f"R@12 {s['recall']:.4f}  cov {s['coverage']:.3f}  newItemR {s['recall@status:new']:.4f}")


if __name__ == "__main__":
    main()
