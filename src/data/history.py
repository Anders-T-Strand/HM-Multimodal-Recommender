"""Per-user purchase sequences built from `past` (everything before the cutoff).

Rows are distinct (user, day, item) triples sorted by user then day, so buying three of the
same item on one day counts once. Sequences are CSR: user u's purchases are
items[offsets[u]:offsets[u + 1]], oldest first.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl


@dataclass
class Histories:
    items: np.ndarray  # int32 [P]
    days: np.ndarray  # int16 [P]
    offsets: np.ndarray  # int64 [n_users + 1]

    @classmethod
    def from_past(cls, past: pl.DataFrame, n_users: int) -> "Histories":
        d = past.select("user", "day", "item").unique(maintain_order=True).sort(["user", "day", "item"])
        users = d["user"].to_numpy()
        offsets = np.searchsorted(users, np.arange(n_users + 1)).astype(np.int64)
        return cls(items=d["item"].to_numpy().astype(np.int32), days=d["day"].to_numpy().astype(np.int16),
                   offsets=offsets)

    def lengths(self, users: np.ndarray) -> np.ndarray:
        return self.offsets[users + 1] - self.offsets[users]

    def last_n(self, users: np.ndarray, n: int, distinct: bool = False) -> np.ndarray:
        """[U, n] most recent items, oldest first, left-padded with -1.

        distinct=True keeps only the latest occurrence of each item (for kNN-style baselines).
        """
        out = np.full((len(users), n), -1, dtype=np.int32)
        for row, u in enumerate(users):
            seq = self.items[self.offsets[u]:self.offsets[u + 1]]
            if distinct and len(seq):
                rev = seq[::-1]
                _, first = np.unique(rev, return_index=True)
                seq = rev[np.sort(first)][::-1]
            seq = seq[-n:]
            if len(seq):
                out[row, n - len(seq):] = seq
        return out
