# GPU-resident training data for the two-tower model.

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
import torch

from src.data.history import Histories

PROFILE_COLS = ("age_bucket", "club_member_status", "fashion_news_frequency")


class GPUHistories:
    """Histories on the GPU with vectorized "last n purchases before day d" lookups."""

    def __init__(self, hist: Histories, device: torch.device):
        n_users = len(hist.offsets) - 1
        counts = np.diff(hist.offsets)
        users_rep = np.repeat(np.arange(n_users, dtype=np.int64), counts)
        self.items = torch.as_tensor(hist.items.astype(np.int64), device=device)
        self.days = torch.as_tensor(hist.days.astype(np.int64), device=device)
        self.offsets = torch.as_tensor(hist.offsets, device=device)
        self.keys = torch.as_tensor(users_rep * 65536 + hist.days.astype(np.int64), device=device)
        self.device = device

    def gather(self, users: torch.Tensor, ref_days: torch.Tensor, n: int):
        """-> items [B, n] (-1 pad, oldest first), mask [B, n], weeks_ago [B, n]."""
        end = torch.searchsorted(self.keys, users * 65536 + ref_days)
        start = self.offsets[users]
        idx = end.unsqueeze(1) - n + torch.arange(n, device=self.device)
        mask = idx >= start.unsqueeze(1)
        idx_c = idx.clamp(min=0)
        items = torch.where(mask, self.items[idx_c], torch.full_like(idx_c, -1))
        weeks = torch.where(mask, (ref_days.unsqueeze(1) - self.days[idx_c]) // 7, torch.zeros_like(idx_c))
        return items, mask, weeks


@dataclass
class TrainExamples:
    users: torch.Tensor
    items: torch.Tensor
    ref_days: torch.Tensor  # first day of the example's week
    log_freq: torch.Tensor  # [n_items] log share of examples per item (for logQ)

    def __len__(self) -> int:
        return len(self.users)


def build_examples(window: pl.DataFrame, cutoff: int, n_items: int, device: torch.device) -> TrainExamples:
    ex = (
        window.select("user", "item", "day")
        .with_columns((cutoff - 7 * ((cutoff - 1 - pl.col("day").cast(pl.Int32)) // 7 + 1)).alias("ref"))
        .select("user", "item", "ref")
        .unique()
        .sort(["user", "ref", "item"])
    )
    items = ex["item"].to_numpy().astype(np.int64)
    counts = np.bincount(items, minlength=n_items).astype(np.float64)
    log_freq = np.log(np.maximum(counts, 1) / counts.sum())
    return TrainExamples(
        users=torch.as_tensor(ex["user"].to_numpy().astype(np.int64), device=device),
        items=torch.as_tensor(items, device=device),
        ref_days=torch.as_tensor(ex["ref"].to_numpy().astype(np.int64), device=device),
        log_freq=torch.as_tensor(log_freq, dtype=torch.float32, device=device),
    )


def profile_table(customers: pl.DataFrame, device: torch.device) -> tuple[torch.Tensor, tuple[int, ...]]:
    """Integer-coded customer profile [n_users, 3] and the cardinality of each column."""
    cols, cards = [], []
    for c in PROFILE_COLS:
        vals = customers[c].fill_null("UNKNOWN")
        cats = sorted(vals.unique().to_list())
        code = {v: i for i, v in enumerate(cats)}
        cols.append(np.array([code[v] for v in vals.to_list()], dtype=np.int64))
        cards.append(len(cats))
    return torch.as_tensor(np.stack(cols, 1), device=device), tuple(cards)
