# Ranking metrics, segmented metrics, beyond-accuracy metrics and bootstrap CIs.
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import polars as pl
import torch


@dataclass
class Targets:
    users: np.ndarray  # sorted eval users [U]
    offsets: np.ndarray  # CSR offsets into items [U + 1]
    items: np.ndarray  # target items grouped by user
    keys: np.ndarray  # sorted user * n_items + item, for fast membership tests
    n_items: int

    @classmethod
    def from_frame(cls, targets: pl.DataFrame, n_items: int) -> "Targets":
        t = targets.sort(["user", "item"])
        u = t["user"].to_numpy().astype(np.int64)
        i = t["item"].to_numpy().astype(np.int64)
        users, starts = np.unique(u, return_index=True)
        offsets = np.append(starts, len(u))
        return cls(users=users, offsets=offsets, items=i, keys=u * n_items + i, n_items=n_items)

    @property
    def n_rel(self) -> np.ndarray:
        return np.diff(self.offsets)

    def hits(self, recs: np.ndarray) -> np.ndarray:
        """recs [U, k] aligned with self.users (-1 = empty slot) -> bool [U, k]."""
        q = self.users[:, None] * self.n_items + recs.astype(np.int64)
        pos = np.searchsorted(self.keys, q)
        pos = np.minimum(pos, len(self.keys) - 1)
        return (self.keys[pos] == q) & (recs >= 0)

    def n_rel_in(self, item_mask: np.ndarray) -> np.ndarray:
        """Per-user count of target items that fall in a boolean item mask."""
        flags = item_mask[self.items].astype(np.int64)
        c = np.concatenate([[0], np.cumsum(flags)])
        return c[self.offsets[1:]] - c[self.offsets[:-1]]


def per_user_accuracy(hits: np.ndarray, n_rel: np.ndarray, k: int = 12) -> dict[str, np.ndarray]:
    h = hits[:, :k].astype(np.float64)
    ranks = np.arange(1, k + 1)
    prec = np.cumsum(h, axis=1) / ranks
    ap = (prec * h).sum(1) / np.minimum(n_rel, k)
    recall = h.sum(1) / n_rel
    disc = 1.0 / np.log2(ranks + 1)
    dcg = (h * disc).sum(1)
    idcg = np.cumsum(disc)[np.minimum(n_rel, k) - 1]
    return {"map": ap, "recall": recall, "ndcg": dcg / idcg, "hit": (h.sum(1) > 0).astype(np.float64)}


def segment_recall(hits: np.ndarray, recs: np.ndarray, tg: Targets, item_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Recall restricted to target items in item_mask. Returns (per-user recall, user positions)."""
    denom = tg.n_rel_in(item_mask)
    in_seg = item_mask[np.maximum(recs, 0)] & (recs >= 0)
    num = (hits & in_seg).sum(1)
    sel = np.flatnonzero(denom > 0)
    return num[sel] / denom[sel], sel


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float, float]:
    """Mean and percentile CI over users resampled with replacement."""
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    v = torch.as_tensor(values, dtype=torch.float64, device="cuda" if torch.cuda.is_available() else "cpu")
    g = torch.Generator(device=v.device).manual_seed(seed)
    means = []
    for _ in range(0, n_boot, 100):
        idx = torch.randint(0, len(v), (100, len(v)), generator=g, device=v.device)
        means.append(v[idx].mean(1))
    m = torch.cat(means)[:n_boot].cpu().numpy()
    return float(values.mean()), float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict[str, float]:
    """CI of mean(a - b) over the same resampled users, plus the share of resamples where a <= b."""
    d = a - b
    mean, lo, hi = bootstrap_ci(d, n_boot, seed)
    return {"diff": mean, "lo": lo, "hi": hi, "significant": bool(lo > 0 or hi < 0)}


@torch.no_grad()
def intra_list_diversity(recs: np.ndarray, ref_emb: torch.Tensor, batch: int = 8192) -> np.ndarray:
    out = []
    k = recs.shape[1]
    for s in range(0, len(recs), batch):
        r = torch.as_tensor(recs[s:s + batch], device=ref_emb.device).long()
        e = ref_emb[r.clamp(min=0)]
        sim = e @ e.transpose(1, 2)
        off = (sim.sum((1, 2)) - sim.diagonal(dim1=1, dim2=2).sum(1)) / (k * (k - 1))
        out.append((1 - off).float().cpu().numpy())
    return np.concatenate(out)


@dataclass
class EvalContext:
    """Everything eval needs for one fold, built once and shared by every model."""

    tg: Targets
    pool: np.ndarray
    item_masks: dict[str, np.ndarray]  # item segment name -> bool mask over all items
    user_segments: dict[str, np.ndarray]  # user segment name -> positions into tg.users
    log2_pop: np.ndarray  # -log2 p(i) per item
    ref_emb: torch.Tensor
    k: int = 12
    n_boot: int = 1000
    extra: dict = field(default_factory=dict)


def build_context(fd, ref_emb: np.ndarray, k: int = 12, n_boot: int = 1000) -> EvalContext:
    items, n_items = fd.items, fd.items.height
    tg = Targets.from_frame(fd.targets, n_items)
    art = fd.articles.select("item", "pattern", "product_group_name").sort("item")

    def mask(expr) -> np.ndarray:
        return items.select(expr.fill_null(False)).to_series().to_numpy()

    masks: dict[str, np.ndarray] = {}
    for seg in ("head", "mid", "tail", "cold"):
        masks[f"pop:{seg}"] = mask(pl.col("pop_segment") == seg)
    for st in ("warm", "new", "dormant"):
        masks[f"status:{st}"] = mask(pl.col("status") == st)
    for b in items["count_bucket"].unique().sort().to_list():
        masks[f"count:{b}"] = mask(pl.col("count_bucket") == b)
    for p in ("plain", "patterned", "other"):
        masks[f"pattern:{p}"] = (art["pattern"] == p).to_numpy()
    for g, n in art.group_by("product_group_name").len().sort("len", descending=True).head(10).iter_rows():
        masks[f"group:{g}"] = (art["product_group_name"] == g).to_numpy()

    useg = pl.DataFrame({"user": tg.users.astype(np.int32)}).join(
        fd.users.select("user", "segment"), on="user", how="left")["segment"].to_numpy()
    user_segments = {s: np.flatnonzero(useg == s) for s in ("new", "dormant", "1-4", "5+")}

    wc = items["window_count"].to_numpy().astype(np.float64)
    in_pool = items["in_pool"].to_numpy()
    p = (wc + 1) / (wc[in_pool].sum() + in_pool.sum())
    emb = torch.as_tensor(ref_emb, device="cuda" if torch.cuda.is_available() else "cpu")
    return EvalContext(tg=tg, pool=fd.pool, item_masks=masks, user_segments=user_segments,
                       log2_pop=-np.log2(p), ref_emb=emb, k=k, n_boot=n_boot)


def evaluate(recs: np.ndarray, ctx: EvalContext, with_ci: bool = True) -> tuple[dict, dict[str, np.ndarray]]:
    """recs [U, k] aligned with ctx.tg.users. Returns (summary metrics, per-user arrays)."""
    tg, k = ctx.tg, ctx.k
    assert recs.shape == (len(tg.users), k), f"recs shape {recs.shape} != {(len(tg.users), k)}"
    hits = tg.hits(recs)
    pu = per_user_accuracy(hits, tg.n_rel, k)
    pu["ild"] = intra_list_diversity(recs, ctx.ref_emb)
    valid = recs >= 0
    pu["novelty"] = np.where(valid, ctx.log2_pop[np.maximum(recs, 0)], 0).sum(1) / np.maximum(valid.sum(1), 1)

    summary: dict = {}
    for m in ("map", "recall", "ndcg", "hit", "ild", "novelty"):
        if with_ci and m in ("map", "recall", "ndcg"):
            mean, lo, hi = bootstrap_ci(pu[m], ctx.n_boot)
            summary[m] = mean
            summary[f"{m}_lo"], summary[f"{m}_hi"] = lo, hi
        else:
            summary[m] = float(pu[m].mean())
    rec_items = np.unique(recs[valid])
    summary["coverage"] = float(np.isin(rec_items, ctx.pool).sum() / len(ctx.pool))
    summary["distinct_items"] = int(len(rec_items))

    # Item-segment recall (long tail, cold start, pattern, product group, count buckets)
    for name, mask in ctx.item_masks.items():
        r, sel = segment_recall(hits, recs, tg, mask)
        summary[f"recall@{name}"] = float(r.mean()) if len(r) else float("nan")
        summary[f"n_users@{name}"] = int(len(sel))
        pu[f"recall@{name}"] = r
        pu[f"users@{name}"] = sel
        # Share of the recommendation slots spent on this segment
        summary[f"slots@{name}"] = float(mask[np.maximum(recs, 0)][valid].mean())
    # User-segment accuracy
    for name, pos in ctx.user_segments.items():
        for m in ("map", "recall", "ndcg"):
            summary[f"{m}@user:{name}"] = float(pu[m][pos].mean()) if len(pos) else float("nan")
        summary[f"n_users@user:{name}"] = int(len(pos))
    return summary, pu
