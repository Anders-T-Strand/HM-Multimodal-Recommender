"""RQ2, item side: can a model find the buyers of a brand-new article?

For every article that had never sold before the test cutoff but was bought in the test week,
score all evaluated customers with each model and measure:
- AUC: probability a buyer is ranked above a non-buyer (0.5 = random)
- buyers@1000: share of the article's buyers among the 1,000 customers ranked highest for it
  (random targeting reaches 1,000 / 68,984 = 1.45% of buyers)

ID-only models and ALS cannot score an article they never saw sold, so they have no entry.
Content kNN scores with the mean frozen CLIP + SBERT vector of each customer's last 20 purchases.

    python scripts/coldstart_audience.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.history import Histories  # noqa: E402
from src.eval.report import LABEL, write_table  # noqa: E402
from src.features.cache import reference_embedding  # noqa: E402
from src.inference import Recommender  # noqa: E402
from src.utils import load_config, utf8_console  # noqa: E402

TAB = Path(__file__).resolve().parents[1] / "reports" / "tables"
MODELS = ["content", "full", "text_only", "image_only", "full_fashionclip", "full_lora",
          "image_only_fashionclip", "image_only_lora"]


def auc_and_top(scores: torch.Tensor, buyers: torch.Tensor, k: int = 1000) -> tuple[float, float]:
    """scores [U], buyers bool [U] -> (AUC, share of buyers in the top k)."""
    order = scores.argsort()
    ranks = torch.empty_like(order, dtype=torch.float64)
    ranks[order] = torch.arange(1, len(scores) + 1, device=scores.device, dtype=torch.float64)
    n_pos = int(buyers.sum())
    n_neg = len(scores) - n_pos
    auc = (ranks[buyers].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    top = scores.topk(k).indices
    return float(auc), float(buyers[top].sum()) / n_pos


def main() -> None:
    utf8_console()
    cfg = load_config("base.yaml")
    rec = Recommender(cfg, MODELS)
    dev = rec.device
    users = rec.eval_users
    new_items = rec.fd.items.filter(pl.col("status") == "new")["item"].to_numpy()
    t = rec.targets.filter(pl.col("item").is_in(new_items.tolist()))
    items = t["item"].unique().sort().to_numpy()
    pos = {u: i for i, u in enumerate(users.tolist())}
    print(f"{len(items):,} new articles bought by {t['user'].n_unique():,} customers ({t.height:,} purchases)")

    # Content kNN user vectors
    ref = torch.as_tensor(reference_embedding(cfg), device=dev)
    hist = Histories.from_past(rec.fd.past, rec.customers.height)
    H = torch.as_tensor(hist.last_n(users, 20), device=dev).long()
    uv_knn = (ref[H.clamp(min=0)] * (H >= 0).unsqueeze(-1)).sum(1)
    uv_knn = torch.nn.functional.normalize(uv_knn, dim=-1)

    scorers = {"content_knn": (uv_knn, ref)}
    for m, lm in rec.models.items():
        scorers[m] = (rec._user_vec(lm, users), lm.item_vecs)

    buyers_of = {int(i): [pos[u] for u in g["user"].to_list()] for (i,), g in t.group_by("item")}
    rows = []
    for name, (uv, iv) in scorers.items():
        aucs, tops = [], []
        S = uv @ iv[torch.as_tensor(items, device=dev).long()].T  # [U, n_items]
        for j, it in enumerate(items):
            b = torch.zeros(len(users), dtype=torch.bool, device=dev)
            b[buyers_of[int(it)]] = True
            a, tp = auc_and_top(S[:, j], b)
            aucs.append(a)
            tops.append(tp)
        w = np.array([len(buyers_of[int(it)]) for it in items], dtype=float)
        rows.append({"model": LABEL.get(name, name), "mean AUC": f"{np.mean(aucs):.3f}",
                     "buyer-weighted AUC": f"{np.average(aucs, weights=w):.3f}",
                     "buyers in top 1,000": f"{np.average(tops, weights=w):.3f}",
                     "lift over random": f"{np.average(tops, weights=w) / (1000 / len(users)):.1f}x"})
        print(rows[-1])
    rows.append({"model": "Random targeting", "mean AUC": "0.500", "buyer-weighted AUC": "0.500",
                 "buyers in top 1,000": f"{1000 / len(users):.3f}", "lift over random": "1.0x"})
    rows.append({"model": "ALS / Two-tower: ID", "mean AUC": "n/a", "buyer-weighted AUC": "n/a",
                 "buyers in top 1,000": "n/a (no vector for an unseen item)", "lift over random": "n/a"})
    write_table(pl.DataFrame(rows), TAB, "coldstart_audience_full")
    keep = {LABEL.get(k, k) for k in ("content_knn", "image_only", "text_only", "content", "full", "full_fashionclip")}
    keep |= {"Random targeting", "ALS / Two-tower: ID"}
    write_table(pl.DataFrame([r for r in rows if r["model"] in keep]), TAB, "coldstart_audience")


if __name__ == "__main__":
    main()
