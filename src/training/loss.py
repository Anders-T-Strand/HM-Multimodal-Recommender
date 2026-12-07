# Sampled softmax over in-batch (and optionally uniform) negatives with logQ correction.

from __future__ import annotations

import torch
import torch.nn.functional as F


def sampled_softmax_loss(u: torch.Tensor, v_pos: torch.Tensor, pos_items: torch.Tensor, temperature: float,
                         log_q_batch: torch.Tensor | None = None, v_neg: torch.Tensor | None = None,
                         neg_items: torch.Tensor | None = None, log_q_neg: float | None = None) -> torch.Tensor:
    """
    u [B, d], v_pos [B, d] unit vectors. pos_items [B] item ids.
    log_q_batch [B]: log expected count of each positive item among in-batch negatives (None = no logQ).
    v_neg [M, d], neg_items [M]: optional uniform negatives with constant log expected count log_q_neg.
    """
    logits = (u @ v_pos.T) / temperature
    if log_q_batch is not None:
        logits = logits - log_q_batch.unsqueeze(0)
    same = pos_items.unsqueeze(0) == pos_items.unsqueeze(1)
    same.fill_diagonal_(False)
    logits = logits.masked_fill(same, float("-inf"))
    if v_neg is not None:
        neg = (u @ v_neg.T) / temperature
        if log_q_neg is not None:
            neg = neg - log_q_neg
        neg = neg.masked_fill(neg_items.unsqueeze(0) == pos_items.unsqueeze(1), float("-inf"))
        logits = torch.cat([logits, neg], dim=1)
    labels = torch.arange(u.shape[0], device=u.device)
    return F.cross_entropy(logits.float(), labels)
