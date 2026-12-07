"""Hyperparameter sweep on the val fold only. Each line of overrides is one trial.

    python scripts/sweep.py --name tune_full --trials "train.temperature=0.05" "train.temperature=0.1"

Results go to runs/sweeps/<name>.json: per trial, its overrides, best val MAP@12 and epoch, and the
full per-epoch log. The test fold is never touched.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.history import Histories  # noqa: E402
from src.data.split import load_fold, load_transactions  # noqa: E402
from src.eval.metrics import build_context, evaluate  # noqa: E402
from src.features.cache import reference_embedding  # noqa: E402
from src.training.train import predict, train_on_fold  # noqa: E402
from src.utils import load_config, resolve_path, set_seed, utf8_console  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="base.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="overrides shared by every trial")
    ap.add_argument("--trials", nargs="+", required=True, help='each trial is a space-separated override string')
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    utf8_console()
    torch.backends.cuda.matmul.allow_tf32 = True
    base = load_config(args.config, args.set)
    tx = load_transactions(base)
    ref = reference_embedding(base)
    n_users = int(json.loads((resolve_path(base, "processed") / "meta.json").read_text())["n_users"])
    fd = load_fold(base, "val", tx)
    hist = Histories.from_past(fd.past, n_users)
    ctx = build_context(fd, ref, n_boot=base["eval"]["bootstrap_resamples"])
    out_path = resolve_path(base, "runs") / "sweeps" / f"{args.name}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(out_path.read_text()) if out_path.exists() else []
    done = {r["trial"] for r in results}

    for trial in args.trials:
        if trial in done:
            continue
        cfg = load_config(args.config, args.set + (trial.split() if trial.strip() else []))
        set_seed(cfg["seed"])

        def eval_fn(model, ghist, profile, cfg=cfg):
            recs = predict(model, fd, ghist, profile, ctx.tg.users, cfg)
            s, _ = evaluate(recs, ctx, with_ci=False)
            return {k: s[k] for k in ("map", "recall", "ndcg", "coverage", "recall@pop:tail", "recall@status:new")}

        print(f"\n--- trial: {trial or '(base)'}", flush=True)
        t0 = time.perf_counter()
        model, log, ghist, profile = train_on_fold(cfg, fd, hist, cfg["train"]["max_epochs"], torch.device("cuda"),
                                                   eval_fn=eval_fn, patience=cfg["train"]["patience"])
        best = next(e for e in log.epochs if e["epoch"] == log.best_epoch)
        results.append({"trial": trial, "best_epoch": log.best_epoch, "best": best, "log": log.epochs,
                        "seconds": round(time.perf_counter() - t0)})
        out_path.write_text(json.dumps(results, indent=1))
        print(f"=== {trial or '(base)'}: best val MAP@12 {log.best_map:.5f} at epoch {log.best_epoch}", flush=True)
        del model, ghist, profile
        gc.collect()
        torch.cuda.empty_cache()

    print("\nsummary (sorted by val MAP@12):")
    for r in sorted(results, key=lambda r: -r["best"]["val_map"]):
        b = r["best"]
        print(f"  {b['val_map']:.5f}  R {b['val_recall']:.4f}  cov {b['val_coverage']:.3f}  "
              f"ep {r['best_epoch']:>2}  {r['trial'] or '(base)'}")


if __name__ == "__main__":
    main()
