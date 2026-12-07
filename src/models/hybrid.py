# Repurchase head + model tail.

from __future__ import annotations

import numpy as np

from src.data.history import Histories


def repurchase_lists(fd, users: np.ndarray, hist: Histories, weeks: int) -> list[list[int]]:
    pool = fd.items["in_pool"].to_numpy()
    since = fd.fold.cutoff - 7 * weeks
    out = []
    for u in users:
        s, e = hist.offsets[u], hist.offsets[u + 1]
        items, days = hist.items[s:e], hist.days[s:e]
        recent = items[(days >= since) & pool[items]][::-1]
        out.append(list(dict.fromkeys(recent.tolist())))
    return out


def blend(head: list[list[int]], ranked: np.ndarray, cap: int, k: int = 12) -> np.ndarray:
    """First min(cap, len(head)) slots from head, then ranked items not already chosen."""
    out = np.empty((len(head), k), dtype=np.int64)
    for r, h in enumerate(head):
        chosen = dict.fromkeys(h[:cap])
        for x in ranked[r]:
            if len(chosen) >= k:
                break
            chosen.setdefault(int(x), None)
        out[r] = list(chosen)[:k]
    return out
