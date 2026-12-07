"""Frozen item encoders. Each returns L2-normalized float32 embeddings indexed by item id.

- CLIP ViT-B/32 (OpenAI weights, open_clip): 512-dim image embeddings.
- FashionCLIP (patrickjohncyh/fashion-clip, a ViT-B/32 CLIP fine-tuned on Farfetch): 512-dim.
- SBERT all-MiniLM-L6-v2: 384-dim text embeddings.

No encoder sees transactions, so none of these can leak across the split.
"""
from __future__ import annotations

import numpy as np
import polars as pl
import torch
from tqdm import tqdm

CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)

TEXT_FIELDS = ("prod_name", "product_type_name", "colour_group_name", "department_name", "detail_desc")


def article_text(articles: pl.DataFrame) -> list[str]:
    """The text the SBERT tower reads: five catalog fields joined into one passage."""
    parts = [pl.col(c).fill_null("").str.strip_chars() for c in TEXT_FIELDS]
    return articles.select(pl.concat_str(parts, separator=". ").alias("t"))["t"].to_list()


def uint8_to_clip_input(batch: np.ndarray, device: torch.device) -> torch.Tensor:
    x = torch.from_numpy(np.ascontiguousarray(batch)).to(device, non_blocking=True)
    x = x.permute(0, 3, 1, 2).float().div_(255.0)
    return (x - CLIP_MEAN.to(device)) / CLIP_STD.to(device)


def load_image_model(name: str, device: torch.device):
    """Returns a callable images[B,3,224,224] -> features[B,512]."""
    if name == "clip_vitb32":
        import open_clip

        # OpenAI's weights were trained with QuickGELU. Plain "ViT-B-32" swaps in GELU and
        # silently degrades the features, so the -quickgelu config is required.
        model, _, _ = open_clip.create_model_and_transforms("ViT-B-32-quickgelu", pretrained="openai")
        model = model.to(device).eval()
        return model.encode_image
    if name == "fashionclip":
        from transformers import CLIPModel

        model = CLIPModel.from_pretrained("patrickjohncyh/fashion-clip").to(device).eval()

        def encode(x: torch.Tensor) -> torch.Tensor:
            out = model.get_image_features(pixel_values=x)
            return out if isinstance(out, torch.Tensor) else out.pooler_output
        return encode
    raise ValueError(f"unknown image encoder {name!r}")


@torch.no_grad()
def encode_images(encode, cache: np.ndarray, has_image: np.ndarray, device: torch.device,
                  batch_size: int = 512) -> np.ndarray:
    n = cache.shape[0]
    out = np.zeros((n, 512), dtype=np.float32)
    idx = np.flatnonzero(has_image)
    for s in tqdm(range(0, len(idx), batch_size), desc="encode images", unit="batch"):
        rows = idx[s:s + batch_size]
        x = uint8_to_clip_input(cache[rows], device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = encode(x)
        f = torch.nn.functional.normalize(f.float(), dim=-1)
        out[rows] = f.cpu().numpy()
    return out


@torch.no_grad()
def encode_text(texts: list[str], device: torch.device, model_name: str, batch_size: int = 512) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=str(device))
    emb = model.encode(texts, batch_size=batch_size, convert_to_numpy=True,
                       normalize_embeddings=True, show_progress_bar=True)
    return emb.astype(np.float32)
