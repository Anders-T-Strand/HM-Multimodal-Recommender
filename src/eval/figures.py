"""Report tables and figures. Everything reads saved runs through report.Runs."""
from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from src.eval.metrics import paired_bootstrap
from src.eval.report import (BASELINE_GRAY, BASELINES, BLUES, ENCODER_COLOR, INK, INK2, LABEL, MODEL_COLOR, SERIES,
                             SURFACE, VARIANTS, Runs, save)


def _f(x, d: int = 4) -> str:
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


# --------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------


def main_table(runs: Runs, names: list[str]) -> pl.DataFrame:
    rows = []
    for n in names:
        m = runs.metrics(n)
        if m is None:
            continue
        seed_note = ""
        if runs.where(n)[0] == "two_tower":
            seeds = runs.seed_metrics(n)
            if len(seeds) > 1:
                maps = np.array([s["map"] for s in seeds])
                seed_note = f"{maps.mean():.4f} ± {maps.std(ddof=1):.4f} (n={len(seeds)})"
        rows.append({
            "model": LABEL.get(n, n),
            "MAP@12": _f(m["map"]), "95% CI": f"[{_f(m['map_lo'])}, {_f(m['map_hi'])}]",
            "seeds mean ± sd": seed_note,
            "Recall@12": _f(m["recall"]), "NDCG@12": _f(m["ndcg"]),
            "coverage": _f(m["coverage"], 3), "ILD": _f(m["ild"], 3), "novelty": _f(m["novelty"], 2),
            "tail recall": _f(m["recall@pop:tail"]), "new-item recall": _f(m["recall@status:new"]),
            "new-customer MAP": _f(m["map@user:new"]),
        })
    return pl.DataFrame(rows)


SEGMENT_COLS = [
    ("user:new", "map", "New customers"), ("user:dormant", "map", "Dormant customers"),
    ("user:1-4", "map", "1-4 purchases"), ("user:5+", "map", "5+ purchases"),
    ("pop:head", "recall", "Head items"), ("pop:mid", "recall", "Mid items"), ("pop:tail", "recall", "Tail items"),
    ("status:new", "recall", "New items"),
    ("pattern:plain", "recall", "Plain"), ("pattern:patterned", "recall", "Patterned"),
]


def segment_value(m: dict, seg: str, metric: str) -> float:
    return m[f"map@{seg}"] if metric == "map" else m[f"recall@{seg}"]


def segment_table(runs: Runs, names: list[str], cols=SEGMENT_COLS) -> pl.DataFrame:
    rows = []
    for n in names:
        m = runs.metrics(n)
        if m is None:
            continue
        r = {"model": LABEL.get(n, n)}
        for seg, metric, lab in cols:
            r[f"{lab} ({'MAP' if metric == 'map' else 'R'})"] = _f(segment_value(m, seg, metric))
        rows.append(r)
    return pl.DataFrame(rows)


def significance_table(runs: Runs, ref: str, others: list[str], metrics=("map", "recall")) -> pl.DataFrame:
    a = runs.per_user(ref)
    rows = []
    for o in others:
        b = runs.per_user(o)
        if a is None or b is None or o == ref:
            continue
        r = {"comparison": f"{LABEL.get(ref, ref)} minus {LABEL.get(o, o)}"}
        for m in metrics:
            p = paired_bootstrap(a[m], b[m])
            r[f"diff {m}@12"] = f"{p['diff']:+.4f}"
            r[f"{m} 95% CI"] = f"[{p['lo']:+.4f}, {p['hi']:+.4f}]"
            r[f"{m} significant"] = "yes" if p["significant"] else "no"
        rows.append(r)
    return pl.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------


def repel_labels(ax, xs, ys, texts, colors=None, dx: float = 6, min_gap: float = 13, fontsize: float = 8.5,
                 ha: str = "left") -> None:
    """Annotate points so labels never overlap vertically when their x positions are close.
    Works in display pixels: labels are placed greedily from top to bottom and pushed down when needed."""
    fig = ax.figure
    fig.canvas.draw()
    trans = ax.transData
    pts = [trans.transform((x, y)) for x, y in zip(xs, ys)]
    order = sorted(range(len(texts)), key=lambda i: -pts[i][1])
    placed: list[tuple[float, float, float]] = []  # (x_px, y_px, width_px)
    for i in order:
        x, y = pts[i]
        w = 0.62 * fontsize * len(texts[i]) * fig.dpi / 72
        gap = min_gap * fig.dpi / 72
        ty = y
        for k in [0] + [s * j for j in range(1, 30) for s in (1, -1)]:
            cand = y + k * gap * 0.5
            if not any(abs(py - cand) < gap and not (x + dx + w < px or px + pw < x + dx) for px, py, pw in placed):
                ty = cand
                break
        placed.append((x + dx, ty, w))
        ax.annotate(texts[i], xy=(xs[i], ys[i]), xytext=(dx, (ty - y) * 72 / fig.dpi), textcoords="offset points",
                    va="center", ha=ha, fontsize=fontsize, color=INK2,
                    arrowprops=dict(arrowstyle="-", color="#c3c2b7", lw=0.6) if abs(ty - y) > 4 else None)


def _color(n: str) -> str:
    return BASELINE_GRAY if n in BASELINES else MODEL_COLOR.get(n, SERIES[0])


def fig_main_bars(runs: Runs, names: list[str], out: Path, name: str = "fig_main_map", title: str | None = None) -> None:
    data = [(n, runs.metrics(n)) for n in names if runs.metrics(n)]
    data.sort(key=lambda x: x[1]["map"])
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(data) + 0.9))
    for i, (n, m) in enumerate(data):
        ax.barh(i, m["map"], height=0.62, color=_color(n), zorder=2)
        ax.errorbar(m["map"], i, xerr=[[m["map"] - m["map_lo"]], [m["map_hi"] - m["map"]]],
                    fmt="none", ecolor=INK2, elinewidth=1, capsize=3, zorder=3)
        ax.text(m["map_hi"] * 1.01 + 0.0002, i, f"{m['map']:.4f}", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(np.arange(len(data)), [LABEL.get(n, n) for n, _ in data], color=INK)
    ax.set_xlabel("MAP@12 on the test week (95% bootstrap CI over customers)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(m["map_hi"] for _, m in data) * 1.2)
    ax.set_title(title or "Test MAP@12: baselines (gray) vs two-tower variants")
    save(fig, out, name)


def fig_segment_heatmap(runs: Runs, names: list[str], out: Path, cols=SEGMENT_COLS,
                        name: str = "fig_segment_heatmap") -> None:
    present = [n for n in names if runs.metrics(n)]
    vals = np.array([[segment_value(runs.metrics(n), s, mt) for s, mt, _ in cols] for n in present], dtype=float)
    rel = vals / np.nanmax(vals, axis=0, keepdims=True)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blues", BLUES)
    fig, ax = plt.subplots(figsize=(0.95 * len(cols) + 2.8, 0.48 * len(present) + 1.8))
    ax.imshow(rel, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(len(present)):
        for j in range(len(cols)):
            v = vals[i, j]
            ax.text(j, i, "" if np.isnan(v) else f"{v * 100:.2f}", ha="center", va="center", fontsize=8,
                    color="#ffffff" if rel[i, j] > 0.62 else INK)
    ax.set_xticks(range(len(cols)), [c[2] for c in cols], rotation=35, ha="right", color=INK)
    ax.set_yticks(range(len(present)), [LABEL.get(n, n) for n in present], color=INK)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    n_user_cols = sum(1 for c in cols if c[0].startswith("user:"))
    if 0 < n_user_cols < len(cols):
        ax.axvline(n_user_cols - 0.5, color=SURFACE, lw=4)
    ax.set_title("Segment results ×100. Customer columns: MAP@12. Item columns: recall@12 within the segment.\n"
                 "Shading is relative to the best model in each column.", fontsize=9.5)
    save(fig, out, name)


def fig_coldstart_curve(runs: Runs, names: list[str], out: Path, buckets: list[str],
                        name: str = "fig_coldstart_curve") -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    x = np.arange(len(buckets))
    for n in names:
        m = runs.metrics(n)
        if m is None:
            continue
        y = [m.get(f"recall@count:{b}", np.nan) for b in buckets]
        base = n in BASELINES
        ax.plot(x, y, color=_color(n), ls="--" if base else "-", marker="s" if base else "o", ms=5, zorder=3)
        ax.annotate(LABEL.get(n, n), (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=INK2)
    ax.set_xticks(x, buckets)
    ax.set_xlabel("Item's purchases in the 12-week training window (0 = new or dormant item)")
    ax.set_ylabel("Recall@12 on test purchases of those items")
    ax.set_xlim(-0.2, len(buckets) + 1.4)
    ax.set_title("Cold-start curve: recall by how much purchase history an item has")
    save(fig, out, name)


def fig_accuracy_coverage(runs: Runs, names: list[str], out: Path, name: str = "fig_accuracy_coverage") -> None:
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    xs, ys, labs = [], [], []
    for n in names:
        m = runs.metrics(n)
        if m is None:
            continue
        base = n in BASELINES
        ax.scatter(m["coverage"], m["map"], s=64, color=_color(n), edgecolor=SURFACE, linewidth=2, zorder=3,
                   marker="s" if base else "o")
        xs.append(m["coverage"]); ys.append(m["map"]); labs.append(LABEL.get(n, n))
    ax.set_xscale("log")
    ax.set_xlim(min(xs) / 1.6, 1.6)
    repel_labels(ax, xs, ys, labs)
    ax.set_xlabel("Catalog coverage (share of the candidate pool recommended to anyone, log scale)")
    ax.set_ylabel("MAP@12")
    ax.set_title("Accuracy vs coverage (squares = baselines, circles = two-tower)")
    save(fig, out, name)


def fig_training_curves(runs: Runs, names: list[str], out: Path, name: str = "fig_training_curves") -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    for n in names:
        log = runs.train_log(n)
        if not log:
            continue
        e = [r["epoch"] for r in log]
        c = MODEL_COLOR.get(n, SERIES[0])
        for ax, key in ((axes[0], "train_loss"), (axes[1], "val_map")):
            ax.plot(e, [r[key] for r in log], color=c, marker="o", ms=4)
            ax.annotate(LABEL.get(n, n).replace("Two-tower: ", ""), (e[-1], log[-1][key]), xytext=(5, 0),
                        textcoords="offset points", va="center", fontsize=8, color=INK2)
    axes[0].set_title("Training loss (sampled softmax, val fold)")
    axes[1].set_title("Validation MAP@12 after each epoch")
    for ax in axes:
        ax.set_xlabel("epoch")
    save(fig, out, name)


def fig_grouped_bars(rows: list[str], groups: list[tuple[str, str, str]], values: dict, out: Path, name: str,
                     title: str, ylabel: str) -> None:
    """rows = x categories. groups = (key, label, color). values[(row, key)] = float."""
    fig, ax = plt.subplots(figsize=(max(7.0, 0.9 * len(rows) + 2), 4.2))
    w = 0.8 / len(groups)
    x = np.arange(len(rows))
    for gi, (key, lab, color) in enumerate(groups):
        ys = [values.get((r, key), np.nan) for r in rows]
        ax.bar(x + (gi - (len(groups) - 1) / 2) * w, ys, width=w * 0.92, color=color, label=lab, zorder=2)
    ax.set_xticks(x, rows, rotation=25, ha="right", color=INK)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title(title)
    save(fig, out, name)


def fig_window(points: dict[str, list[tuple[float, float, float, float]]], out: Path, name: str = "fig_window") -> None:
    """points[name] = [(weeks, map, lo, hi), ...]"""
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    all_weeks = sorted({p[0] for v in points.values() for p in v})
    for i, (n, pts) in enumerate(points.items()):
        pts = sorted(pts)
        xs = np.array([all_weeks.index(p[0]) for p in pts])
        ys = [p[1] for p in pts]
        c = BASELINE_GRAY if n in BASELINES else MODEL_COLOR.get(n, SERIES[0])
        ax.errorbar(xs, ys, yerr=[[p[1] - p[2] for p in pts], [p[3] - p[1] for p in pts]], color=c, marker="o",
                    capsize=3, ls="--" if n in BASELINES else "-")
        ax.annotate(LABEL.get(n, n), (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=8.5, color=INK2)
    ax.set_xticks(range(len(all_weeks)), ["all (2 yr)" if w >= 999 else f"{int(w)} wk" for w in all_weeks])
    ax.set_xlabel("Training window")
    ax.set_ylabel("Test MAP@12")
    ax.set_xlim(-0.3, len(all_weeks) + 0.6)
    ax.set_title("More training data: test MAP@12 by training-window length")
    save(fig, out, name)


ENC_GROUPS = [("clip_vitb32", "Frozen CLIP", ENCODER_COLOR["clip_vitb32"]),
              ("fashionclip", "FashionCLIP", ENCODER_COLOR["fashionclip"]),
              ("clip_lora", "LoRA-adapted CLIP", ENCODER_COLOR["clip_lora"])]


# --------------------------------------------------------------------------------------
# Purchase-level analysis (RQ2 curve with fine buckets)
# --------------------------------------------------------------------------------------

FINE_EDGES = [1, 3, 6, 11, 26, 51, 101, 251, 501, 1001]


def fine_bucket_labels(edges=FINE_EDGES) -> list[str]:
    labels = ["0"]
    for lo, hi in zip(edges[:-1], edges[1:]):
        labels.append(f"{lo}-{hi - 1}")
    labels.append(f"{edges[-1]}+")
    return labels


def pair_hits(runs: Runs, fd, names: list[str]) -> pl.DataFrame:
    """One row per test purchase (user, item) with the item's window count and a hit flag per model."""
    from src.eval.runs import run_dir

    t = fd.targets.sort(["user", "item"]).join(fd.items.select("item", "window_count", "status"), on="item")
    users = fd.targets["user"].unique().sort().to_numpy()
    pos = np.searchsorted(users, t["user"].to_numpy())
    items = t["item"].to_numpy()[:, None]
    for n in names:
        w = runs.where(n)
        if not w:
            continue
        recs = np.load(run_dir(runs.cfg, *w, runs.tag) / "recs.npy")
        t = t.with_columns(pl.Series(f"hit_{n}", (recs[pos] == items).any(1)))
    labels = fine_bucket_labels()
    edges = np.array(FINE_EDGES)
    b = np.searchsorted(edges, t["window_count"].to_numpy(), side="right")
    return t.with_columns(pl.Series("bucket", [labels[i] for i in b]))


def fig_coldstart_fine(pairs: pl.DataFrame, names: list[str], out: Path, name: str = "fig_coldstart_curve") -> pl.DataFrame:
    labels = fine_bucket_labels()
    present = [n for n in names if f"hit_{n}" in pairs.columns]
    agg = pairs.group_by("bucket").agg([pl.len().alias("purchases")] + [pl.col(f"hit_{n}").mean().alias(n) for n in present])
    agg = agg.with_columns(pl.col("bucket").replace_strict({l: i for i, l in enumerate(labels)}).alias("o")).sort("o")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.15, 1]})
    x = np.arange(agg.height)
    zoom = int(np.flatnonzero(agg["bucket"].to_numpy() == "101-250")[0]) + 1
    for k, ax in enumerate(axes):
        sl = slice(0, agg.height) if k == 0 else slice(0, zoom)
        ends_x, ends_y, ends_l = [], [], []
        for n in present:
            y = agg[n].to_numpy()[sl]
            base = n in BASELINES
            ax.plot(x[sl], y, color=_color(n), ls="--" if base else "-", marker="s" if base else "o", ms=4.5, zorder=3,
                    label=LABEL.get(n, n).replace("Two-tower: ", "TT: "))
            ends_x.append(x[sl][-1]); ends_y.append(y[-1]); ends_l.append(LABEL.get(n, n).replace("Two-tower: ", "TT: "))
        if k == 0:
            ax.set_xticks(x[sl], list(agg["bucket"][sl]), fontsize=7.5, rotation=40, ha="right")
            ax.set_xlim(-0.4, x[sl][-1] + 0.4)
            ax.legend(loc="upper left", fontsize=8)
        else:
            ax.set_xticks(x[sl], [f"{b}" + chr(10) + f"({p / 1000:.1f}k)" for b, p in zip(agg["bucket"][sl], agg["purchases"][sl])],
                          fontsize=7.5)
            ax.set_xlim(-0.3, x[sl][-1] + 2.2)
            repel_labels(ax, ends_x, ends_y, ends_l, fontsize=8)
    axes[0].set_ylabel("Share of test purchases recommended to the buyer")
    axes[0].set_title("All items")
    axes[1].set_title("Zoom: items with at most 250 sales")
    fig.supxlabel("Item's purchases in the 12-week training window (right panel: test purchases in that bucket, thousands)",
                  fontsize=9, color=INK2, y=-0.02)
    fig.suptitle("Cold-start curve: hit rate by how much purchase history an item has", x=0.01, ha="left",
                 fontsize=11, fontweight="semibold")
    save(fig, out, name)
    return agg.drop("o")


def accuracy_table(runs: Runs, names: list[str]) -> pl.DataFrame:
    rows = []
    for n in names:
        m = runs.metrics(n)
        if m is None:
            continue
        seeds = runs.seed_metrics(n) if runs.where(n)[0] == "two_tower" else []
        maps = np.array([s["map"] for s in seeds])
        rows.append({"model": LABEL.get(n, n),
                     "MAP@12 [95% CI]": f"{m['map']:.4f} [{m['map_lo']:.4f}, {m['map_hi']:.4f}]",
                     "3 seeds mean ± sd": f"{maps.mean():.5f} ± {maps.std(ddof=1):.5f}" if len(maps) > 1 else "",
                     "Recall@12": f"{m['recall']:.4f}", "NDCG@12": f"{m['ndcg']:.4f}"})
    return pl.DataFrame(rows)


def beyond_table(runs: Runs, names: list[str]) -> pl.DataFrame:
    rows = []
    for n in names:
        m = runs.metrics(n)
        if m is None:
            continue
        rows.append({"model": LABEL.get(n, n), "coverage": f"{m['coverage']:.3f}", "diversity (ILD)": f"{m['ild']:.3f}",
                     "novelty": f"{m['novelty']:.2f}", "tail recall": f"{m['recall@pop:tail']:.4f}",
                     "new-item recall": f"{m['recall@status:new']:.4f}",
                     "head share of slots": f"{m['slots@pop:head']:.2f}"})
    return pl.DataFrame(rows)
