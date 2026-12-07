"""Non-deep baselines. Each takes a FoldData (never its targets) and returns [U, k] item ids
for the requested users, drawn from the fold's candidate pool.
"""
from __future__ import annotations

import numpy as np
import polars as pl
import scipy.sparse as sp

from src.data.history import Histories
from src.retrieval.index import fill, topk


def _pool_mask(fd) -> np.ndarray:
    return fd.items["in_pool"].to_numpy()


def popularity_ranking(fd, half_life: float | None = None) -> np.ndarray:
    """Pool items sorted by (optionally time-decayed) window sales, best first."""
    w = fd.window.select("day", "item")
    if half_life is None:
        weight = pl.lit(1.0)
    else:
        weight = 0.5 ** ((fd.fold.cutoff - 1 - pl.col("day").cast(pl.Float64)) / half_life)
    score = w.group_by("item").agg(weight.sum().alias("s")) if half_life else w.group_by("item").agg(pl.len().cast(pl.Float64).alias("s"))
    pool = pl.DataFrame({"item": fd.pool.astype(np.int32)})
    ranked = pool.join(score, on="item", how="left").fill_null(0.0).sort(["s", "item"], descending=[True, False])
    return ranked["item"].to_numpy().astype(np.int64)


def popularity(fd, users: np.ndarray, k: int = 12) -> np.ndarray:
    top = popularity_ranking(fd)[:k]
    return np.tile(top, (len(users), 1))


def recency_popularity(fd, users: np.ndarray, k: int = 12, half_life: float = 7.0) -> np.ndarray:
    top = popularity_ranking(fd, half_life)[:k]
    return np.tile(top, (len(users), 1))


def repurchase(fd, users: np.ndarray, hist: Histories, k: int = 12, weeks: int = 4,
               half_life: float = 7.0) -> np.ndarray:
    pool = _pool_mask(fd)
    since = fd.fold.cutoff - 7 * weeks
    lists = []
    for u in users:
        s, e = hist.offsets[u], hist.offsets[u + 1]
        items, days = hist.items[s:e], hist.days[s:e]
        recent = items[(days >= since) & pool[items]][::-1]  # newest first
        lists.append(list(dict.fromkeys(recent.tolist())))
    return fill(lists, popularity_ranking(fd, half_life), k)


def cooccurrence(fd, users: np.ndarray, hist: Histories, k: int = 12, max_items_per_user: int = 30,
                 neighbors: int = 50, history_len: int = 20, half_life: float = 7.0) -> np.ndarray:
    n_items = fd.items.height
    pool = _pool_mask(fd)
    # Distinct user-item pairs in the window, each user's most recent max_items_per_user items.
    pairs = (
        fd.window.select("user", "item", "day")
        .group_by("user", "item").agg(pl.col("day").max())
        .sort(["user", "day"], descending=[False, True])
        .with_columns(pl.int_range(pl.len()).over("user").alias("r"))
        .filter(pl.col("r") < max_items_per_user)
    )
    u_idx, i_idx = pairs["user"].to_numpy(), pairs["item"].to_numpy()
    _, u_dense = np.unique(u_idx, return_inverse=True)
    X = sp.csr_matrix((np.ones(len(u_dense), dtype=np.float32), (u_dense, i_idx)),
                      shape=(u_dense.max() + 1, n_items))
    C = (X.T @ X).tocsr()
    C.setdiag(0)
    C.eliminate_zeros()
    cnt = np.asarray(X.sum(0)).ravel()
    # P(j | i) = C[i, j] / count(i), restricted to pool items and the top `neighbors` per row.
    rows, cols, vals = [], [], []
    for i in range(n_items):
        s, e = C.indptr[i], C.indptr[i + 1]
        if s == e:
            continue
        js, cs = C.indices[s:e], C.data[s:e]
        keep = pool[js]
        js, cs = js[keep], cs[keep]
        if len(js) > neighbors:
            top = np.argpartition(-cs, neighbors)[:neighbors]
            js, cs = js[top], cs[top]
        rows.append(np.full(len(js), i))
        cols.append(js)
        vals.append(cs / cnt[i])
    P = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_items, n_items))

    H = hist.last_n(users, history_len, distinct=True)  # oldest first
    pos_w = 1.0 / np.arange(history_len, 0, -1)  # newest item weight 1, older 1/2, 1/3, ...
    r_idx, c_idx = np.nonzero(H >= 0)
    Hm = sp.csr_matrix((pos_w[c_idx], (r_idx, H[r_idx, c_idx])), shape=(len(users), n_items))
    S = (Hm @ P).tocsr()
    lists = []
    for r in range(len(users)):
        s, e = S.indptr[r], S.indptr[r + 1]
        js, vs = S.indices[s:e], S.data[s:e]
        if len(js) > k:
            top = np.argpartition(-vs, k)[:k]
            js, vs = js[top], vs[top]
        lists.append(js[np.argsort(-vs)].tolist())
    return fill(lists, popularity_ranking(fd, half_life), k)


def als(fd, users: np.ndarray, hist: Histories, k: int = 12, factors: int = 128, regularization: float = 0.05,
        iterations: int = 15, alpha: float = 10.0, history_len: int = 20, half_life: float = 7.0,
        seed: int = 42) -> np.ndarray:
    from implicit.als import AlternatingLeastSquares

    n_items = fd.items.height
    w = fd.window.group_by("user", "item").agg(pl.len().alias("c"))
    u_idx, i_idx = w["user"].to_numpy(), w["item"].to_numpy()
    _, u_dense = np.unique(u_idx, return_inverse=True)
    X = sp.csr_matrix((w["c"].to_numpy().astype(np.float32), (u_dense, i_idx)), shape=(u_dense.max() + 1, n_items))
    from threadpoolctl import threadpool_limits

    model = AlternatingLeastSquares(factors=factors, regularization=regularization, iterations=iterations,
                                    alpha=alpha, random_state=seed, use_gpu=False)
    with threadpool_limits(1, "blas"):  # implicit parallelizes itself, BLAS threads only contend
        model.fit(X, show_progress=False)

    # Fold in every eval user from their own recent history (same input the two-tower gets).
    # Items unseen in the window have untrained factors, so they are dropped from the history.
    known = fd.items["window_count"].to_numpy() > 0
    H = hist.last_n(users, history_len)
    H = np.where((H >= 0) & known[np.maximum(H, 0)], H, -1)
    r_idx, c_idx = np.nonzero(H >= 0)
    U = sp.csr_matrix((np.ones(len(r_idx), dtype=np.float32), (r_idx, H[r_idx, c_idx])), shape=(len(users), n_items))
    U.sum_duplicates()
    has = np.asarray(U.sum(1)).ravel() > 0
    pool = fd.pool[known[fd.pool]]
    lists: list[list[int]] = [[] for _ in users]
    rows = np.flatnonzero(has)
    with threadpool_limits(1, "blas"):
        for s in range(0, len(rows), 4096):
            rr = rows[s:s + 4096]
            ids, _ = model.recommend(rr, U[rr], N=k, filter_already_liked_items=False, recalculate_user=True,
                                     items=pool)
            for j, r in enumerate(rr):
                lists[r] = ids[j].tolist()
    return fill(lists, popularity_ranking(fd, half_life), k)


def content_knn(fd, users: np.ndarray, hist: Histories, ref_emb: np.ndarray, k: int = 12,
                history_len: int = 20, half_life: float = 7.0) -> np.ndarray:
    H = hist.last_n(users, history_len)
    mask = H >= 0
    E = ref_emb[np.maximum(H, 0)] * mask[..., None]
    uv = E.sum(1)
    norm = np.linalg.norm(uv, axis=1, keepdims=True)
    has = norm[:, 0] > 0
    uv = uv / np.maximum(norm, 1e-8)
    recs = topk(uv, ref_emb, fd.pool, k=k, backend="torch")
    lists = [recs[r].tolist() if has[r] else [] for r in range(len(users))]
    return fill(lists, popularity_ranking(fd, half_life), k)
