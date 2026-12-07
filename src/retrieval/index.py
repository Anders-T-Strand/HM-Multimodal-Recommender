# Top-k retrieval over the candidate pool.

from __future__ import annotations

import numpy as np
import torch


def build_faiss_index(item_vecs: np.ndarray):
    import faiss

    index = faiss.IndexFlatIP(item_vecs.shape[1])
    index.add(np.ascontiguousarray(item_vecs, dtype=np.float32))
    return index


def topk(user_vecs: np.ndarray | torch.Tensor, item_vecs: np.ndarray | torch.Tensor, pool: np.ndarray,
         k: int = 12, backend: str = "torch", batch: int = 8192) -> np.ndarray:
    """Return [U, k] item ids from `pool`, best first. item_vecs is indexed by item id."""
    if backend == "faiss":
        uv = user_vecs.detach().float().cpu().numpy() if isinstance(user_vecs, torch.Tensor) else user_vecs
        iv = item_vecs.detach().float().cpu().numpy() if isinstance(item_vecs, torch.Tensor) else item_vecs
        index = build_faiss_index(iv[pool])
        _, idx = index.search(np.ascontiguousarray(uv, dtype=np.float32), k)
        return pool[idx]

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    iv = torch.as_tensor(item_vecs, device=dev, dtype=torch.float32)[torch.as_tensor(pool, device=dev).long()]
    uv = torch.as_tensor(user_vecs, device=dev, dtype=torch.float32)
    out = []
    with torch.no_grad():
        for s in range(0, len(uv), batch):
            out.append((uv[s:s + batch] @ iv.T).topk(k, dim=1).indices.cpu().numpy())
    return pool[np.concatenate(out)]


def fill(recs: list[list[int]] | np.ndarray, fallback: np.ndarray, k: int = 12) -> np.ndarray:
    """Pad each list to k distinct items using `fallback` in order (e.g. recency popularity)."""
    out = np.empty((len(recs), k), dtype=np.int64)
    fb = [int(x) for x in fallback[: 4 * k]]
    for r, row in enumerate(recs):
        seen = dict.fromkeys(int(x) for x in row if x >= 0)
        if len(seen) < k:
            for x in fb:
                seen.setdefault(x, None)
                if len(seen) >= k:
                    break
        out[r] = list(seen)[:k]
    return out
