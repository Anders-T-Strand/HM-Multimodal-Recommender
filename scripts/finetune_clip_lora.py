"""RQ4: LoRA-adapt CLIP to H&M images and cache the adapted image embeddings as emb_clip_lora.npy.

    python scripts/finetune_clip_lora.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features.images import open_image_cache  # noqa: E402
from src.features.lora_clip import captions, encode_with, finetune  # noqa: E402
from src.utils import load_config, resolve_path, set_seed, utf8_console  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="base.yaml")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    args = ap.parse_args()
    utf8_console()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = torch.device("cuda")
    proc, cache_dir = resolve_path(cfg, "processed"), resolve_path(cfg, "cache")
    articles = pl.read_parquet(proc / "articles.parquet")
    cache = open_image_cache(cache_dir / "images_224.npy")
    has_image = np.load(cache_dir / "has_image.npy")

    model, info = finetune(cache, has_image, captions(articles), device, epochs=args.epochs, batch=args.batch,
                           lr=args.lr, rank=args.rank, alpha=2 * args.rank, seed=cfg["seed"])
    emb = encode_with(model, cache, has_image, device)
    np.save(cache_dir / "emb_clip_lora.npy", emb)

    # Sanity: how far did the adapted embeddings move from frozen CLIP?
    frozen = np.load(cache_dir / "emb_clip_vitb32.npy")
    cos = (emb[has_image] * frozen[has_image]).sum(1)
    info["cosine_to_frozen_mean"] = float(cos.mean())
    out = resolve_path(cfg, "runs") / "lora"
    out.mkdir(parents=True, exist_ok=True)
    (out / "lora_metrics.json").write_text(json.dumps(info, indent=1))
    print(f"saved emb_clip_lora.npy, mean cosine to frozen CLIP {cos.mean():.3f}")


if __name__ == "__main__":
    main()
