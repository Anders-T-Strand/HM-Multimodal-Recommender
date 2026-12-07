# Tables and figures for the report and slides, built only from saved runs (no retraining).

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from src.eval.metrics import paired_bootstrap  # noqa: E402
from src.eval.runs import load_metrics, load_per_user, run_dir  # noqa: E402

SURFACE = "#fcfcfb"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
BLUES = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6",
         "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
BASELINE_GRAY = "#898781"

# Fixed entity -> color, never re-assigned by rank.
MODEL_COLOR = {
    "full": SERIES[0], "id_only": SERIES[1], "content": SERIES[2], "text_only": SERIES[3],
    "image_only": SERIES[4],
}
ENCODER_COLOR = {"clip_vitb32": SERIES[0], "fashionclip": SERIES[1], "clip_lora": SERIES[2]}

LABEL = {
    "popularity": "Popularity", "recency_popularity": "Recency popularity", "repurchase": "Repurchase",
    "cooccurrence": "Co-occurrence", "als": "ALS", "content_knn": "Content kNN (frozen)",
    "image_only": "Two-tower: image", "text_only": "Two-tower: text", "id_only": "Two-tower: ID",
    "content": "Two-tower: image+text", "full": "Two-tower: image+text+ID",
    "image_only_fashionclip": "Two-tower: image (FashionCLIP)", "image_only_lora": "Two-tower: image (LoRA-CLIP)",
    "full_fashionclip": "Two-tower: full (FashionCLIP)", "full_lora": "Two-tower: full (LoRA-CLIP)",
    "full_nologq": "Two-tower: full, no logQ", "full_w4": "Two-tower: full, 4-week window",
    "full_w26": "Two-tower: full, 26-week window", "full_wall": "Two-tower: full, all history",
}
BASELINES = ["popularity", "recency_popularity", "cooccurrence", "als", "content_knn", "repurchase"]
VARIANTS = ["image_only", "text_only", "id_only", "content", "full"]


def style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED,
        "ytick.color": MUTED, "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "semibold",
        "axes.titlesize": 11, "axes.titlelocation": "left", "legend.frameon": False,
        "lines.linewidth": 2, "lines.markersize": 7,
    })


def save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def md_table(df: pl.DataFrame) -> str:
    cols = df.columns
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.iter_rows():
        lines.append("| " + " | ".join("" if v is None else str(v) for v in row) + " |")
    return "\n".join(lines)


def write_table(df: pl.DataFrame, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    df.write_csv(out / f"{name}.csv")
    (out / f"{name}.md").write_text(md_table(df) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------


class Runs:
    """Locates baseline and two-tower results for one fold tag (e.g. test_w12)."""

    def __init__(self, cfg: dict, tag: str = "test_w12"):
        self.cfg, self.tag = cfg, tag

    def where(self, name: str) -> tuple[str, str] | None:
        if run_dir(self.cfg, "baselines", name, self.tag).exists():
            return "baselines", name
        for seed_name in (f"{name}_s{self.cfg['seed']}", name):
            if run_dir(self.cfg, "two_tower", seed_name, self.tag).exists():
                return "two_tower", seed_name
        return None

    def metrics(self, name: str) -> dict | None:
        w = self.where(name)
        return load_metrics(self.cfg, *w, self.tag) if w else None

    def per_user(self, name: str) -> dict | None:
        w = self.where(name)
        return load_per_user(self.cfg, *w, self.tag) if w else None

    def seed_metrics(self, name: str) -> list[dict]:
        root = run_dir(self.cfg, "two_tower", name, self.tag).parent.parent
        out = []
        for d in sorted(root.glob(f"{name}_s*")):
            p = d / self.tag / "metrics.json"
            if p.exists():
                out.append(json.loads(p.read_text()))
        return out

    def train_log(self, name: str, tag: str | None = None) -> list[dict]:
        w = self.where(name)
        if not w:
            return []
        p = run_dir(self.cfg, *w, tag or self.tag.replace("test", "val")) / "train_log.json"
        return json.loads(p.read_text()) if p.exists() else []
