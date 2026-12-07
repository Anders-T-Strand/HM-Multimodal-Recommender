"""Build every table (reports/tables) and figure (reports/figures) from saved runs.

    python scripts/make_report_assets.py

Sections are skipped quietly when their runs do not exist yet.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.preprocess import day_to_date  # noqa: E402
from src.data.split import get_fold, load_fold, load_transactions  # noqa: E402
from src.eval import figures as F  # noqa: E402
from src.eval.metrics import paired_bootstrap  # noqa: E402
from src.eval.report import (BASELINE_GRAY, BASELINES, INK2, LABEL, MODEL_COLOR, SERIES, VARIANTS, Runs,  # noqa: E402
                             save, style, write_table)
from src.eval.runs import load_metrics, run_dir  # noqa: E402
from src.features.cache import has_image, load_embedding  # noqa: E402
from src.utils import load_config, resolve_path, utf8_console  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG, TAB = ROOT / "reports" / "figures", ROOT / "reports" / "tables"


def dataset_section(cfg: dict) -> None:
    tx = load_transactions(cfg)
    arts = pl.read_parquet(resolve_path(cfg, "processed") / "articles.parquet")
    custs = pl.read_parquet(resolve_path(cfg, "processed") / "customers.parquet")
    rows = [
        ("transactions", f"{tx.height:,}"),
        ("date range", f"{day_to_date(int(tx['day'].min()))} to {day_to_date(int(tx['day'].max()))}"),
        ("customers", f"{custs.height:,}"), ("articles", f"{arts.height:,}"),
        ("articles with an image", f"{int(has_image(cfg).sum()):,}"),
        ("articles missing detail_desc", f"{arts['detail_desc'].null_count():,}"),
        ("customers missing age", f"{custs['age'].null_count():,}"),
    ]
    for name in ("val", "test"):
        fd = load_fold(cfg, name, tx)
        t = fd.targets.join(fd.items.select("item", "status"), on="item")
        rows += [
            (f"{name}: training window", f"{day_to_date(fd.fold.window_start)} to {day_to_date(fd.fold.cutoff - 1)}"
                                         f" ({fd.window.height:,} purchases)"),
            (f"{name}: target week", f"{day_to_date(fd.fold.cutoff)} to {day_to_date(fd.fold.target_end - 1)}"),
            (f"{name}: evaluated customers", f"{fd.targets['user'].n_unique():,}"),
            (f"{name}: target purchases (unique pairs)", f"{fd.targets.height:,}"),
            (f"{name}: candidate pool", f"{len(fd.pool):,} items"),
            (f"{name}: targets on new items", f"{(t['status'] == 'new').mean():.1%}"),
        ]
    write_table(pl.DataFrame(rows, schema=["quantity", "value"], orient="row"), TAB, "dataset")

    # Weekly volume with the split marked
    test = get_fold(cfg, "test")
    weekly = (tx.with_columns(((test.cutoff + 6 - pl.col("day").cast(pl.Int32)) // 7).alias("wk"))
              .group_by("wk").len().sort("wk", descending=True))
    wk = weekly["wk"].to_numpy()
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    x = np.array([day_to_date(test.cutoff + 6 - 7 * w) for w in wk])
    ax.plot(x, weekly["len"].to_numpy() / 1000, color=SERIES[0], lw=1.6)
    val = get_fold(cfg, "val")
    ax.axvspan(day_to_date(val.window_start), day_to_date(val.cutoff), color=SERIES[0], alpha=0.10, lw=0)
    ax.axvspan(day_to_date(val.cutoff), day_to_date(test.cutoff), color=SERIES[1], alpha=0.35, lw=0)
    ax.axvspan(day_to_date(test.cutoff), day_to_date(test.target_end), color=SERIES[4], alpha=0.5, lw=0)
    ax.text(day_to_date(val.window_start + 3), ax.get_ylim()[1] * 0.92, "12-week window", fontsize=8.5, color=INK2)
    ax.text(day_to_date(val.cutoff - 60), ax.get_ylim()[1] * 0.80, "val week → test week", fontsize=8.5, color=INK2)
    ax.set_ylabel("purchases per week (thousands)")
    ax.set_title("Weekly purchases, Sep 2018 to Sep 2020, with the time split")
    save(fig, FIG, "fig_timeline")

    # Popularity skew in the training window
    fd = load_fold(cfg, "test", tx)
    counts = np.sort(fd.items.filter(pl.col("window_count") > 0)["window_count"].to_numpy())[::-1]
    share = np.cumsum(counts) / counts.sum()
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    xs = np.arange(1, len(counts) + 1) / len(counts)
    ax.plot(xs * 100, share * 100, color=SERIES[0])
    for frac in (0.2, 0.5):
        i = int(frac * len(counts)) - 1
        ax.scatter([frac * 100], [share[i] * 100], color=SERIES[0], s=36, zorder=3)
        ax.annotate(f"top {int(frac * 100)}% of items = {share[i]:.0%} of purchases", (frac * 100, share[i] * 100),
                    xytext=(8, -14), textcoords="offset points", fontsize=8.5, color=INK2)
    ax.set_xlabel("% of items sold in the window (most popular first)")
    ax.set_ylabel("% of window purchases")
    ax.set_title("Popularity skew (test fold, 12-week window)")
    save(fig, FIG, "fig_popularity_skew")


def embedding_probe(cfg: dict) -> None:
    import torch

    arts = pl.read_parquet(resolve_path(cfg, "processed") / "articles.parquet")
    mask = has_image(cfg)
    rng = np.random.default_rng(0)
    q = rng.choice(np.flatnonzero(mask), 2000, replace=False)
    rows = []
    for name in ("clip_vitb32", "fashionclip", "clip_lora", "sbert"):
        p = resolve_path(cfg, "cache") / f"emb_{name}.npy"
        if not p.exists():
            continue
        e = torch.from_numpy(load_embedding(cfg, name)).cuda()
        e[~torch.from_numpy(mask).cuda()] = 0
        s = e[q] @ e.T
        s[torch.arange(len(q)), torch.from_numpy(q).cuda()] = -9
        nn = s.topk(10, dim=1).indices.cpu().numpy()
        r = {"encoder": name}
        for col in ("product_type_name", "colour_group_name", "graphical_appearance_name", "product_group_name"):
            lab = arts[col].to_numpy()
            r[col] = f"{np.mean(lab[nn] == lab[q][:, None]):.3f}"
        rows.append(r)
    r = {"encoder": "random"}
    for col in ("product_type_name", "colour_group_name", "graphical_appearance_name", "product_group_name"):
        lab = arts[col].to_numpy()
        r[col] = f"{np.mean(lab[rng.choice(len(lab), (2000, 10))] == lab[q][:, None]):.3f}"
    rows.append(r)
    write_table(pl.DataFrame(rows), TAB, "embedding_probe")


def main() -> None:
    utf8_console()
    style()
    cfg = load_config("base.yaml")
    runs = Runs(cfg, "test_w12")
    dataset_section(cfg)
    embedding_probe(cfg)

    main_names = BASELINES + VARIANTS
    write_table(F.main_table(runs, main_names), TAB, "main_results_full")
    write_table(F.accuracy_table(runs, main_names), TAB, "main_results")
    write_table(F.beyond_table(runs, main_names), TAB, "beyond_accuracy")
    F.fig_main_bars(runs, main_names, FIG)
    write_table(F.segment_table(runs, main_names), TAB, "segments")
    F.fig_segment_heatmap(runs, ["recency_popularity", "repurchase", "als", "content_knn"] + VARIANTS, FIG)
    fd_test = load_fold(cfg, "test")
    pairs = F.pair_hits(runs, fd_test, ["repurchase", "als", "content_knn"] + VARIANTS)
    curve = F.fig_coldstart_fine(pairs, ["als", "content_knn"] + VARIANTS, FIG)
    write_table(curve.with_columns([pl.col(c).round(4) for c in curve.columns if c not in ("bucket", "purchases")]),
                TAB, "coldstart_curve")
    F.fig_accuracy_coverage(runs, main_names, FIG)
    F.fig_training_curves(runs, VARIANTS, FIG)
    if runs.metrics("full"):
        write_table(F.significance_table(runs, "full", BASELINES + [v for v in VARIANTS if v != "full"]), TAB,
                    "significance_full_vs_others")
        write_table(F.significance_table(runs, "content", ["id_only", "image_only", "text_only"]), TAB,
                    "significance_content_vs_others")

    # RQ1 summary: one row per modality variant, paired difference against ID only
    params = {"image_only": "2.1M", "text_only": "2.1M", "id_only": "29.0M", "content": "2.3M", "full": "29.5M"}
    mods = {"image_only": "image", "text_only": "text", "id_only": "ID", "content": "image + text",
            "full": "image + text + ID"}
    ref_pu = runs.per_user("id_only")
    rows = []
    for n in ["full", "id_only", "content", "text_only", "image_only"]:
        m = runs.metrics(n)
        if m is None:
            continue
        seeds = np.array([x["map"] for x in runs.seed_metrics(n)])
        d = "" if n == "id_only" or ref_pu is None else paired_bootstrap(runs.per_user(n)["map"], ref_pu["map"])
        rows.append({"variant": mods[n], "params": params[n],
                     "MAP@12 (3 seeds)": f"{seeds.mean():.5f} ± {seeds.std(ddof=1):.5f}" if len(seeds) > 1 else f"{m['map']:.4f}",
                     "vs ID only [95% CI]": "" if not d else f"{d['diff']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]",
                     "Recall@12": f"{m['recall']:.4f}", "plain R": f"{m['recall@pattern:plain']:.4f}",
                     "patterned R": f"{m['recall@pattern:patterned']:.4f}", "new-item R": f"{m['recall@status:new']:.4f}",
                     "coverage": f"{m['coverage']:.3f}"})
    write_table(pl.DataFrame(rows), TAB, "modality_summary")

    # Product-group breakdown for the modality variants
    groups = [k.split(":", 1)[1] for k in (runs.metrics("full") or {}) if k.startswith("recall@group:")]
    if groups:
        vals = {(g, n): runs.metrics(n)[f"recall@group:{g}"] for g in groups for n in VARIANTS if runs.metrics(n)}
        F.fig_grouped_bars(groups, [(n, LABEL[n].replace("Two-tower: ", ""), MODEL_COLOR[n]) for n in VARIANTS],
                           vals, FIG, "fig_product_groups", "Recall@12 within each product group (test)",
                           "recall@12")
        tab = [{"product group": g, **{LABEL[n]: f"{vals.get((g, n), float('nan')):.4f}" for n in VARIANTS}}
               for g in groups]
        write_table(pl.DataFrame(tab), TAB, "product_groups")

    # RQ4: image encoders
    enc_runs = {"clip_vitb32": ("image_only", "full"), "fashionclip": ("image_only_fashionclip", "full_fashionclip"),
                "clip_lora": ("image_only_lora", "full_lora")}
    if all(runs.metrics(v[0]) for v in enc_runs.values()):
        rows, vals = [], {}
        cats = [k.split(":", 1)[1] for k in runs.metrics("full") if k.startswith("recall@group:")]
        for enc, (img_run, full_run) in enc_runs.items():
            mi, mf = runs.metrics(img_run), runs.metrics(full_run)
            rows.append({"image encoder": dict((g[0], g[1]) for g in F.ENC_GROUPS)[enc],
                         "image-only MAP@12": f"{mi['map']:.4f} [{mi['map_lo']:.4f}, {mi['map_hi']:.4f}]",
                         "image-only new-item R": f"{mi['recall@status:new']:.4f}",
                         "image-only patterned R": f"{mi['recall@pattern:patterned']:.4f}",
                         "full MAP@12": f"{mf['map']:.4f} [{mf['map_lo']:.4f}, {mf['map_hi']:.4f}]" if mf else "",
                         "full new-item R": f"{mf['recall@status:new']:.4f}" if mf else ""})
            for c in cats + ["pattern:plain", "pattern:patterned"]:
                key = f"recall@group:{c}" if ":" not in c else f"recall@{c}"
                vals[(c.replace("pattern:", ""), enc)] = mi.get(key, np.nan)
        write_table(pl.DataFrame(rows), TAB, "rq4_encoders")
        sig = []
        for a, b, lab in (("image_only_fashionclip", "image_only", "image only: FashionCLIP minus frozen CLIP"),
                          ("image_only_lora", "image_only", "image only: LoRA-CLIP minus frozen CLIP"),
                          ("image_only_fashionclip", "image_only_lora", "image only: FashionCLIP minus LoRA-CLIP"),
                          ("full_fashionclip", "full", "full: FashionCLIP minus frozen CLIP"),
                          ("full_lora", "full", "full: LoRA-CLIP minus frozen CLIP")):
            pa, pb = runs.per_user(a), runs.per_user(b)
            if pa is None or pb is None:
                continue
            d = paired_bootstrap(pa["map"], pb["map"])
            sig.append({"comparison": lab, "diff MAP@12": f"{d['diff']:+.4f}",
                        "95% CI": f"[{d['lo']:+.4f}, {d['hi']:+.4f}]", "significant": "yes" if d["significant"] else "no"})
        write_table(pl.DataFrame(sig), TAB, "significance_rq4")
        F.fig_grouped_bars([c.replace("pattern:", "") for c in cats + ["pattern:plain", "pattern:patterned"]],
                           F.ENC_GROUPS, vals, FIG, "fig_rq4_categories",
                           "Image-only two-tower: recall@12 by category for each image encoder", "recall@12")
    lora = resolve_path(cfg, "runs") / "lora" / "lora_metrics.json"
    if lora.exists():
        info = json.loads(lora.read_text())
        rows = [{"stage": s, **{k: f"{v:.3f}" for k, v in info[s].items()}} for s in ("before", "after")]
        write_table(pl.DataFrame(rows), TAB, "lora_image_text_retrieval")

    # logQ ablation
    if runs.metrics("full") and runs.metrics("full_nologq"):
        rows = []
        for n, lab in (("full", "with logQ"), ("full_nologq", "without logQ")):
            m = runs.metrics(n)
            rows.append({"model": f"Two-tower: image+text+ID, {lab}", "MAP@12": f"{m['map']:.4f}",
                         "95% CI": f"[{m['map_lo']:.4f}, {m['map_hi']:.4f}]", "coverage": f"{m['coverage']:.3f}",
                         "novelty": f"{m['novelty']:.2f}", "tail recall": f"{m['recall@pop:tail']:.4f}",
                         "new-item recall": f"{m['recall@status:new']:.4f}",
                         "head slot share": f"{m['slots@pop:head']:.3f}"})
        write_table(pl.DataFrame(rows), TAB, "logq_ablation")
        write_table(F.significance_table(runs, "full", ["full_nologq"], metrics=("map", "recall")), TAB,
                    "significance_logq")

    # Training-data amount: full two-tower and ALS on the same windows
    pts: dict[str, list] = {}
    rows = []
    for weeks in (1, 2, 4, 12, 26, 999):
        tag = f"test_w{'all' if weeks == 999 else weeks}"
        r = Runs(cfg, tag)
        n = "full" if weeks == 12 else f"full_w{'all' if weeks == 999 else weeks}"
        m, a = r.metrics(n), r.metrics("als")
        if m:
            pts.setdefault("full", []).append((weeks, m["map"], m["map_lo"], m["map_hi"]))
        if a:
            pts.setdefault("als", []).append((weeks, a["map"], a["map_lo"], a["map_hi"]))
        if m or a:
            rows.append({"window": "all history (2 years)" if weeks == 999 else f"{weeks} week{'s' if weeks > 1 else ''}",
                         "two-tower MAP@12 [95% CI]": f"{m['map']:.4f} [{m['map_lo']:.4f}, {m['map_hi']:.4f}]" if m else "not run",
                         "ALS MAP@12 [95% CI]": f"{a['map']:.4f} [{a['map_lo']:.4f}, {a['map_hi']:.4f}]" if a else "not run"})
    if len(pts.get("full", [])) > 1:
        F.fig_window(pts, FIG)
        write_table(pl.DataFrame(rows), TAB, "window_ablation")

    # Hybrids (every tag, so the window-tuned blends appear too)
    hroot = resolve_path(cfg, "runs") / "hybrid"
    if hroot.exists():
        from src.eval.runs import load_per_user
        rows, hp = [], {}
        for d in sorted(hroot.glob("repurchase+*")):
            for td in sorted(d.glob("test_*")):
                if not (td / "metrics.json").exists():
                    continue
                m = json.loads((td / "metrics.json").read_text())
                p = json.loads((td / "params.json").read_text())
                if "tt_run" in p:
                    tt = p["tt_run"]
                    tt_wk = "all" if tt.endswith("_wall") else ("26 wk" if tt.endswith("_w26") else "12 wk")
                    tail = f"ALS + {LABEL.get(tt, tt).replace('Two-tower: full, all history', 'two-tower (image+text+ID)')}, two-tower in {p['ratio']} of 4 tail slots"
                    wk = f"ALS {p.get('als_weeks', 1)} wk, two-tower {tt_wk}"
                else:
                    tail = LABEL.get(p["source"], p["source"])
                    wk = td.name.replace("test_w", "") + (" wk" if td.name != "test_wall" else "")
                rows.append({"model": f"Repurchase + {tail}", "window": wk, "head slots": p["cap"],
                             "MAP@12": f"{m['map']:.4f}", "95% CI": f"[{m['map_lo']:.4f}, {m['map_hi']:.4f}]",
                             "Recall@12": f"{m['recall']:.4f}", "coverage": f"{m['coverage']:.3f}"})
                hp[(d.name, td.name)] = load_per_user(cfg, "hybrid", d.name, td.name)
        write_table(pl.DataFrame(rows).sort("MAP@12", descending=True), TAB, "hybrid")
        keep = {("repurchase+als+full_wall", "test_w12"), ("repurchase+als", "test_w1"), ("repurchase+full_wall", "test_wall"),
                ("repurchase+full", "test_w12"), ("repurchase+als", "test_w12"), ("repurchase+recency_popularity", "test_w12")}
        keys = [(d.name, td.name) for d in sorted(hroot.glob("repurchase+*")) for td in sorted(d.glob("test_*"))
                if (td / "metrics.json").exists()]
        main_rows = [r for r, k in zip(rows, keys) if k in keep]
        write_table(pl.DataFrame(main_rows).sort("MAP@12", descending=True), TAB, "hybrid_main")
        sig = []
        pairs = [(("repurchase+full", "test_w12"), ("repurchase+recency_popularity", "test_w12"), "Repurchase + two-tower vs repurchase alone (12 wk)"),
                 (("repurchase+full", "test_w12"), ("repurchase+als", "test_w12"), "Repurchase + two-tower vs repurchase + ALS (both 12 wk)"),
                 (("repurchase+full", "test_w12"), ("repurchase+id_only", "test_w12"), "Repurchase + full vs repurchase + ID-only tower (12 wk)"),
                 (("repurchase+als", "test_w1"), ("repurchase+full_wall", "test_wall"), "Repurchase + ALS (1 wk) vs repurchase + two-tower (all history)"),
                 (("repurchase+als+full_wall", "test_w12"), ("repurchase+als", "test_w1"), "Final blend vs repurchase + ALS (1 wk)"),
                 (("repurchase+als+full", "test_w12"), ("repurchase+als+id_only", "test_w12"), "Blend with full vs blend with ID-only tower (12 wk towers)")]
        for a, b, lab in pairs:
            if a in hp and b in hp:
                d = paired_bootstrap(hp[a]["map"], hp[b]["map"])
                sig.append({"comparison": lab, "diff MAP@12 [95% CI]": f"{d['diff']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]",
                            "significant": "yes" if d["significant"] else "no"})
        write_table(pl.DataFrame(sig), TAB, "significance_hybrid")

    print("tables:", sorted(p.name for p in TAB.glob("*.md")))
    print("figures:", sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
