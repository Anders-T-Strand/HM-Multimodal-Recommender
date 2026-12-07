# Two-tower retrieval model with modality switches.

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MODALITIES = {
    "image_only": ("image",),
    "text_only": ("text",),
    "id_only": ("id",),
    "content": ("image", "text"),
    "full": ("image", "text", "id"),
}
WEEKS_AGO_EDGES = torch.tensor([1, 2, 3, 4, 8, 16, 52])  # -> 8 buckets


class ItemTower(nn.Module):
    def __init__(self, n_items: int, modality: str, image_emb: np.ndarray, text_emb: np.ndarray,
                 has_image: np.ndarray, id_dim: int = 256, hidden: int = 512, out_dim: int = 256,
                 dropout: float = 0.1):
        super().__init__()
        self.mods = MODALITIES[modality]
        self.n_items = n_items
        in_dim = 0
        if "image" in self.mods:
            self.register_buffer("image_emb", torch.as_tensor(image_emb, dtype=torch.float16), persistent=False)
            self.register_buffer("has_image", torch.as_tensor(has_image, dtype=torch.bool), persistent=False)
            self.missing_image = nn.Parameter(torch.zeros(image_emb.shape[1]))
            self.image_norm = nn.LayerNorm(image_emb.shape[1])
            in_dim += image_emb.shape[1]
        if "text" in self.mods:
            self.register_buffer("text_emb", torch.as_tensor(text_emb, dtype=torch.float16), persistent=False)
            self.text_norm = nn.LayerNorm(text_emb.shape[1])
            in_dim += text_emb.shape[1]
        if "id" in self.mods:
            self.id_emb = nn.Embedding(n_items + 1, id_dim)  # last row = unknown / dropped ID
            nn.init.normal_(self.id_emb.weight, std=0.02)
            self.id_norm = nn.LayerNorm(id_dim)
            in_dim += id_dim
        # item -> ID row. Items never sold in the training window map to the shared unknown row.
        self.register_buffer("id_map", torch.full((n_items,), n_items, dtype=torch.long), persistent=False)
        self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, out_dim))

    @property
    def has_content(self) -> bool:
        return "image" in self.mods or "text" in self.mods

    def set_known_items(self, known: np.ndarray) -> None:
        m = torch.full((self.n_items,), self.n_items, dtype=torch.long)
        idx = torch.as_tensor(np.flatnonzero(known), dtype=torch.long)
        m[idx] = idx
        self.id_map.copy_(m.to(self.id_map.device))

    def forward(self, items: torch.Tensor, id_dropout: float = 0.0) -> torch.Tensor:
        parts = []
        if "image" in self.mods:
            img = self.image_emb[items].float()
            img = torch.where(self.has_image[items].unsqueeze(-1), img, self.missing_image)
            parts.append(self.image_norm(img))
        if "text" in self.mods:
            parts.append(self.text_norm(self.text_emb[items].float()))
        if "id" in self.mods:
            ids = self.id_map[items]
            if self.training and id_dropout > 0:
                ids = torch.where(torch.rand_like(ids, dtype=torch.float) < id_dropout,
                                  torch.full_like(ids, self.n_items), ids)
            parts.append(self.id_norm(self.id_emb(ids)))
        return F.normalize(self.mlp(torch.cat(parts, dim=-1)), dim=-1)


class UserTower(nn.Module):
    def __init__(self, dim: int = 256, n_layers: int = 2, n_heads: int = 4, history_len: int = 20,
                 dropout: float = 0.1, profile_cards: tuple[int, ...] | None = None, profile_dim: int = 16):
        super().__init__()
        self.cls = nn.Parameter(torch.randn(dim) * 0.02)
        self.pos = nn.Embedding(history_len + 1, dim)
        self.weeks_ago = nn.Embedding(len(WEEKS_AGO_EDGES) + 1, dim)
        self.pad_vec = nn.Parameter(torch.zeros(dim), requires_grad=False)
        layer = nn.TransformerEncoderLayer(dim, n_heads, dim_feedforward=4 * dim, dropout=dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.profile = nn.ModuleList([nn.Embedding(c, profile_dim) for c in profile_cards]) if profile_cards else None
        extra = profile_dim * len(profile_cards) if profile_cards else 0
        self.proj = nn.Sequential(nn.Linear(dim + extra, dim), nn.GELU(), nn.Linear(dim, dim))
        self.register_buffer("edges", WEEKS_AGO_EDGES.clone(), persistent=False)

    def forward(self, hist_vecs: torch.Tensor, hist_mask: torch.Tensor, weeks_ago: torch.Tensor,
                profile: torch.Tensor | None = None) -> torch.Tensor:
        """hist_vecs [B, N, d], hist_mask [B, N] (True = real item), weeks_ago [B, N] int, profile [B, P]."""
        b, n, d = hist_vecs.shape
        wk = torch.bucketize(weeks_ago.clamp(min=0), self.edges, right=True)
        x = hist_vecs + self.weeks_ago(wk)
        x = torch.where(hist_mask.unsqueeze(-1), x, self.pad_vec)
        x = torch.cat([self.cls.expand(b, 1, d), x], dim=1) + self.pos.weight[: n + 1]
        pad = torch.cat([torch.zeros(b, 1, dtype=torch.bool, device=x.device), ~hist_mask], dim=1)
        h = self.norm(self.encoder(x, src_key_padding_mask=pad)[:, 0])
        if self.profile is not None:
            h = torch.cat([h] + [emb(profile[:, i]) for i, emb in enumerate(self.profile)], dim=-1)
        return F.normalize(self.proj(h), dim=-1)


class TwoTower(nn.Module):
    def __init__(self, item_tower: ItemTower, user_tower: UserTower):
        super().__init__()
        self.items = item_tower
        self.users = user_tower

    def encode_users(self, hist_items: torch.Tensor, hist_mask: torch.Tensor, weeks_ago: torch.Tensor,
                     profile: torch.Tensor | None, id_dropout: float = 0.0) -> torch.Tensor:
        v = self.items(hist_items.clamp(min=0), id_dropout=id_dropout)
        return self.users(v, hist_mask, weeks_ago, profile)

    @torch.no_grad()
    def all_item_vectors(self, batch: int = 32768) -> torch.Tensor:
        dev = next(self.parameters()).device
        out = []
        for s in range(0, self.items.n_items, batch):
            idx = torch.arange(s, min(s + batch, self.items.n_items), device=dev)
            out.append(self.items(idx))
        return torch.cat(out)
