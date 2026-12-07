"""Phase 2: decode images once, then cache frozen CLIP / FashionCLIP / SBERT item embeddings.

    python scripts/encode_items.py                     # image cache + clip_vitb32 + sbert
    python scripts/encode_items.py --only fashionclip   # one encoder
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.load import articles_with_images, image_path  # noqa: E402
from src.features.encoders import article_text, encode_images, encode_text, load_image_model  # noqa: E402
from src.features.images import build_image_cache, open_image_cache  # noqa: E402
from src.utils import load_config, resolve_path, set_seed, utf8_console  # noqa: E402

TARGETS = ("images", "clip_vitb32", "fashionclip", "sbert")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="base.yaml")
    ap.add_argument("--only", nargs="*", choices=TARGETS, default=["images", "clip_vitb32", "sbert"])
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    utf8_console()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    raw, proc, cache = (resolve_path(cfg, k) for k in ("raw", "processed", "cache"))
    cache.mkdir(parents=True, exist_ok=True)
    articles = pl.read_parquet(proc / "articles.parquet")
    device = torch.device("cuda")

    img_cache, mask_path = cache / "images_224.npy", cache / "has_image.npy"
    if "images" in args.only:
        t0 = time.perf_counter()
        have = articles_with_images(raw)
        paths = [image_path(raw, a) if a in have else None for a in articles["article_id"].to_list()]
        has_image = build_image_cache(paths, img_cache, workers=args.workers)
        np.save(mask_path, has_image)
        print(f"image cache: {has_image.sum():,}/{len(has_image):,} items with images "
              f"({time.perf_counter() - t0:.0f}s)")

    for name in ("clip_vitb32", "fashionclip"):
        if name in args.only:
            t0 = time.perf_counter()
            emb = encode_images(load_image_model(name, device), open_image_cache(img_cache),
                                np.load(mask_path), device)
            np.save(cache / f"emb_{name}.npy", emb)
            print(f"{name}: {emb.shape} ({time.perf_counter() - t0:.0f}s)")

    if "sbert" in args.only:
        t0 = time.perf_counter()
        emb = encode_text(article_text(articles), device, cfg["model"]["text_encoder"])
        np.save(cache / "emb_sbert.npy", emb)
        print(f"sbert: {emb.shape} ({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
