"""Phase 4+: train a two-tower variant with the val -> test protocol, then evaluate it.

    python scripts/train.py --config exp1_full.yaml
    python scripts/train.py --set model.modality=text_only --name text_only
    python scripts/train.py --config exp1_full.yaml --extra-seeds 43 44   # more test-only seeds

Writes runs/<group>/<name>_s<seed>/{val_w12,test_w12}/ with metrics, per-user arrays, recs,
plus train_log.json, config.yaml and model.pt (gitignored).
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
import time
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.history import Histories  # noqa: E402
from src.data.split import load_fold, load_transactions  # noqa: E402
from src.eval.metrics import build_context, evaluate  # noqa: E402
from src.eval.runs import fmt_ci, run_dir, save_result  # noqa: E402
from src.features.cache import reference_embedding  # noqa: E402
from src.training.train import predict, train_on_fold  # noqa: E402
from src.utils import load_config, resolve_path, set_seed, utf8_console  # noqa: E402


def free_gpu() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def run_fold(cfg, fold_name, tx, n_users, ref, epochs, device, group, run_name, with_val_eval):
    fd = load_fold(cfg, fold_name, tx)
    hist = Histories.from_past(fd.past, n_users)
    ctx = build_context(fd, ref, k=cfg["eval"]["k"], n_boot=cfg["eval"]["bootstrap_resamples"])
    users = ctx.tg.users
    keep = ("map", "recall", "ndcg", "coverage", "recall@pop:tail", "recall@status:new", "ild")

    def eval_fn(model, ghist, profile):
        recs = predict(model, fd, ghist, profile, users, cfg, backend="torch")
        s, _ = evaluate(recs, ctx, with_ci=False)
        return {k: s[k] for k in keep}

    t0 = time.perf_counter()
    model, log, ghist, profile = train_on_fold(
        cfg, fd, hist, epochs, device, eval_fn=eval_fn if with_val_eval else None,
        patience=cfg["train"]["patience"] if with_val_eval else None, log_prefix=f"  [{fd.fold.tag}] ")
    train_s = time.perf_counter() - t0
    recs = predict(model, fd, ghist, profile, users, cfg, backend="faiss")
    summary, pu = evaluate(recs, ctx, with_ci=True)
    summary["best_epoch"], summary["train_seconds"] = log.best_epoch, round(train_s, 1)
    d = save_result(cfg, group, run_name, fd.fold.tag, summary, pu, recs,
                    params={"model": cfg["model"], "train": cfg["train"], "seed": cfg["seed"]})
    (d / "train_log.json").write_text(json.dumps(log.epochs, indent=1))
    (d / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    torch.save(model.state_dict(), d / "model.pt")
    print(f"  [{fd.fold.tag}] MAP@12 {fmt_ci(summary, 'map', digits=5)}  R@12 {summary['recall']:.4f}  "
          f"NDCG@12 {summary['ndcg']:.4f}  cov {summary['coverage']:.3f}  tailR {summary['recall@pop:tail']:.4f}  "
          f"newItemR {summary['recall@status:new']:.4f}  best_epoch {log.best_epoch}  ({train_s:.0f}s)", flush=True)
    del model, ghist, profile
    free_gpu()
    return log.best_epoch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="base.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--name", default=None, help="run name (default: model.modality)")
    ap.add_argument("--group", default=None, help="runs/<group> (default: train.group from config)")
    ap.add_argument("--epochs", type=int, default=None, help="skip val and train test for this many epochs")
    ap.add_argument("--extra-seeds", nargs="*", type=int, default=[], help="extra test-only seeds")
    ap.add_argument("--val-only", action="store_true")
    args = ap.parse_args()
    utf8_console()
    cfg = load_config(args.config, args.set)
    set_seed(cfg["seed"])
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    name = args.name or cfg["train"].get("run_name") or cfg["model"]["modality"]
    group = args.group or cfg["train"].get("group", "two_tower")
    tx = load_transactions(cfg)
    ref = reference_embedding(cfg)
    n_users = int(json.loads((resolve_path(cfg, "processed") / "meta.json").read_text())["n_users"])
    print(f"run {group}/{name}  seed={cfg['seed']}  modality={cfg['model']['modality']}  "
          f"image={cfg['model']['image_encoder']}  logq={cfg['train']['logq']}  weeks={cfg['split']['train_weeks']}")

    run_name = f"{name}_s{cfg['seed']}"
    if args.epochs is None:
        best_epoch = run_fold(cfg, "val", tx, n_users, ref, cfg["train"]["max_epochs"], device, group, run_name, True)
    else:
        best_epoch = args.epochs
    if args.val_only:
        return
    run_fold(cfg, "test", tx, n_users, ref, best_epoch, device, group, run_name, False)

    for seed in args.extra_seeds:
        c = copy.deepcopy(cfg)
        c["seed"] = seed
        set_seed(seed)
        print(f"extra seed {seed}: test only, {best_epoch} epochs")
        run_fold(c, "test", tx, n_users, ref, best_epoch, device, group, f"{name}_s{seed}", False)
    (run_dir(cfg, group, run_name, "").parent / "best_epoch.txt").write_text(str(best_epoch))


if __name__ == "__main__":
    main()
