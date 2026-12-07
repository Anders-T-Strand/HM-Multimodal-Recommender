"""Load cached item embeddings by name. Rows are indexed by item id."""
from __future__ import annotations

import numpy as np

from src.utils import resolve_path


def load_embedding(cfg: dict, name: str) -> np.ndarray:
    return np.load(resolve_path(cfg, "cache") / f"emb_{name}.npy")


def has_image(cfg: dict) -> np.ndarray:
    return np.load(resolve_path(cfg, "cache") / "has_image.npy")


def reference_embedding(cfg: dict) -> np.ndarray:
    """Frozen CLIP + SBERT, concatenated and L2-normalized. Used for intra-list diversity and the
    content-kNN baseline, so every model is measured in the same space."""
    e = np.concatenate([load_embedding(cfg, "clip_vitb32"), load_embedding(cfg, "sbert")], axis=1)
    return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-8)
