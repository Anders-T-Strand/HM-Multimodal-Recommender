"""Architecture diagram of the two-tower model -> reports/figures/fig_architecture.png"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eval.report import INK, INK2, MUTED, SERIES, SURFACE, style  # noqa: E402

FROZEN = "#f0efec"   # neutral: pretrained, not trained here
LEARNED = "#cde2fb"  # light blue: trained here
OUT = "#2a78d6"


def box(ax, x, y, w, h, text, fill, edge=None, color=INK, size=8.6, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", linewidth=1,
                                facecolor=fill, edgecolor=edge or "#c3c2b7"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=color, weight=weight)


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10, color=MUTED, lw=1.1))


def main() -> None:
    style()
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    # Item tower (left)
    ax.text(0.2, 5.35, "Item tower (one article)", fontsize=10.5, weight="semibold", color=INK)
    box(ax, 0.2, 4.35, 1.55, 0.6, "Product photo\nCLIP ViT-B/32 · 512", FROZEN)
    box(ax, 1.9, 4.35, 1.55, 0.6, "Catalog text\nSBERT MiniLM · 384", FROZEN)
    box(ax, 3.6, 4.35, 1.4, 0.6, "Item ID\nembedding · 256", LEARNED)
    for x in (0.97, 2.67, 4.3):
        arrow(ax, x, 4.35, x, 3.95)
    box(ax, 0.2, 3.45, 4.8, 0.45, "LayerNorm per modality  →  concatenate active modalities", LEARNED)
    arrow(ax, 2.6, 3.45, 2.6, 3.1)
    box(ax, 0.2, 2.6, 4.8, 0.45, "MLP  in → 512 → 256  (GELU, dropout 0.1)  →  L2 normalize", LEARNED)
    arrow(ax, 2.6, 2.6, 2.6, 2.25)
    box(ax, 1.6, 1.8, 2.0, 0.42, "item vector  v", OUT, edge=OUT, color="#ffffff", weight="semibold")
    ax.text(0.2, 1.25, "Modality switches: image_only · text_only · id_only ·\ncontent (image+text) · full (image+text+ID)",
            fontsize=8.3, color=INK2)
    ax.text(0.2, 0.7, "ID dropout 10%: hides the ID so content can stand in\nfor items with no purchases yet",
            fontsize=8.3, color=INK2)

    # User tower (right)
    ax.text(5.6, 5.35, "User tower (one customer)", fontsize=10.5, weight="semibold", color=INK)
    box(ax, 5.6, 4.35, 2.6, 0.6, "Last 20 purchases, each through\nthe same item tower", LEARNED)
    box(ax, 8.35, 4.35, 1.95, 0.6, "+ weeks-ago and\nposition embeddings", LEARNED)
    arrow(ax, 6.9, 4.35, 6.9, 3.95)
    arrow(ax, 8.35, 4.65, 8.2, 4.65)
    box(ax, 5.6, 3.45, 4.7, 0.45, "[CLS] + sequence → Transformer encoder (2 layers, 4 heads, d=256)", LEARNED, size=8.2)
    arrow(ax, 6.9, 3.45, 6.9, 3.1)
    box(ax, 5.6, 2.6, 2.6, 0.45, "[CLS] output + profile embeddings", LEARNED)
    box(ax, 8.35, 2.6, 1.95, 0.45, "age · club · newsletter", LEARNED)
    arrow(ax, 8.35, 2.82, 8.2, 2.82)
    arrow(ax, 6.9, 2.6, 6.9, 2.25)
    box(ax, 5.9, 1.8, 2.0, 0.42, "user vector  u", OUT, edge=OUT, color="#ffffff", weight="semibold")

    # Score
    arrow(ax, 3.6, 2.0, 4.55, 2.0)
    arrow(ax, 5.9, 2.0, 5.15, 2.0)
    ax.text(4.85, 2.0, "u·v / τ", ha="center", va="center", fontsize=10, weight="semibold", color=INK)
    box(ax, 5.6, 0.55, 4.7, 0.85,
        "Training: sampled softmax over in-batch negatives (batch 4,096)\nwith logQ correction, AdamW, cosine schedule, bf16\n"
        "Inference: exact FAISS inner-product search → top 12 of ~44k items", SURFACE, size=8.3)
    arrow(ax, 4.85, 1.8, 5.6, 1.1)

    ax.add_patch(FancyBboxPatch((0.2, 0.08), 0.25, 0.18, boxstyle="round,pad=0.01", facecolor=FROZEN, edgecolor="#c3c2b7"))
    ax.text(0.52, 0.17, "pretrained, frozen", fontsize=8, va="center", color=INK2)
    ax.add_patch(FancyBboxPatch((2.1, 0.08), 0.25, 0.18, boxstyle="round,pad=0.01", facecolor=LEARNED, edgecolor="#c3c2b7"))
    ax.text(2.42, 0.17, "trained here", fontsize=8, va="center", color=INK2)
    out = Path(__file__).resolve().parents[1] / "reports" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig_architecture.png", dpi=200, bbox_inches="tight", facecolor=SURFACE)
    print("saved", out / "fig_architecture.png")


if __name__ == "__main__":
    main()
