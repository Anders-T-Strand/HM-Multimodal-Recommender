"""
domain-adapt CLIP ViT-B/32 to H&M with LoRA, then cache its image embeddings.
"""
from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from torchvision.ops import roi_align
from tqdm import tqdm

from src.features.encoders import uint8_to_clip_input

HF_CLIP = "openai/clip-vit-base-patch32"


def _feat(out) -> torch.Tensor:
    """transformers 5 returns an output object from get_*_features. pooler_output holds the
    projected 512-dim embedding."""
    return out if isinstance(out, torch.Tensor) else out.pooler_output


def captions(articles: pl.DataFrame) -> list[str]:
    return articles.select(
        pl.format("{}, {} {}. {}",
                  pl.col("prod_name").fill_null(""), pl.col("colour_group_name").fill_null(""),
                  pl.col("product_type_name").fill_null(""), pl.col("detail_desc").fill_null(""))
    ).to_series().to_list()


def augment(x: torch.Tensor, gen: torch.Generator, scale=(0.75, 1.0), ratio=(0.85, 1.15)) -> torch.Tensor:
    b, _, h, w = x.shape
    dev = x.device
    area = torch.empty(b, device=dev).uniform_(*scale, generator=gen) * h * w
    logr = torch.empty(b, device=dev).uniform_(math.log(ratio[0]), math.log(ratio[1]), generator=gen)
    ar = logr.exp()
    cw = (area * ar).sqrt().clamp(max=w)
    ch = (area / ar).sqrt().clamp(max=h)
    x0 = torch.rand(b, device=dev, generator=gen) * (w - cw)
    y0 = torch.rand(b, device=dev, generator=gen) * (h - ch)
    boxes = torch.stack([torch.arange(b, device=dev, dtype=x.dtype), x0, y0, x0 + cw, y0 + ch], 1)
    out = roi_align(x, boxes, output_size=(h, w), aligned=True)
    flip = torch.rand(b, device=dev, generator=gen) < 0.5
    return torch.where(flip[:, None, None, None], out.flip(-1), out)


@torch.no_grad()
def image_text_recall(model, cache, rows, ids, mask, device, ks=(1, 5, 10)) -> dict[str, float]:
    """Image -> text retrieval among the holdout articles."""
    model.eval()
    iv, tv = [], []
    for s in range(0, len(rows), 256):
        r = rows[s:s + 256]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            iv.append(F.normalize(_feat(model.get_image_features(pixel_values=uint8_to_clip_input(cache[r], device))).float(), dim=-1))
            tv.append(F.normalize(_feat(model.get_text_features(input_ids=ids[r].to(device),
                                                                attention_mask=mask[r].to(device))).float(), dim=-1))
    iv, tv = torch.cat(iv), torch.cat(tv)
    rank = (iv @ tv.T).argsort(dim=1, descending=True)
    correct = rank == torch.arange(len(rows), device=device)[:, None]
    return {f"i2t_R@{k}": float(correct[:, :k].any(1).float().mean()) for k in ks}


def finetune(cache: np.ndarray, has_image: np.ndarray, texts: list[str], device: torch.device, epochs: int = 3,
             batch: int = 512, lr: float = 2e-4, rank: int = 16, alpha: int = 32, holdout_frac: float = 0.02,
             seed: int = 42, log=print):
    from peft import LoraConfig, get_peft_model
    from transformers import CLIPModel, CLIPTokenizer

    torch.manual_seed(seed)
    tok = CLIPTokenizer.from_pretrained(HF_CLIP)
    enc = tok(texts, padding="max_length", truncation=True, max_length=77, return_tensors="pt")
    ids, mask = enc["input_ids"], enc["attention_mask"]

    rng = np.random.default_rng(seed)
    items = rng.permutation(np.flatnonzero(has_image))
    n_hold = int(len(items) * holdout_frac)
    hold, train = np.sort(items[:n_hold]), items[n_hold:]

    model = CLIPModel.from_pretrained(HF_CLIP).to(device)
    before = image_text_recall(model, cache, hold, ids, mask, device)
    log(f"holdout image->text before LoRA: {before}")

    model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.05,
                                             target_modules=["q_proj", "k_proj", "v_proj", "out_proj"]))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"LoRA trainable params: {trainable:,}")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    steps_per_epoch = len(train) // batch
    total = steps_per_epoch * epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 50) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    scale = model.base_model.model.logit_scale.exp().detach()
    gen = torch.Generator(device=device).manual_seed(seed)
    pool = ThreadPoolExecutor(max_workers=2)
    curve = []

    for epoch in range(epochs):
        model.train()
        order = rng.permutation(train)
        batches = [np.sort(order[i * batch:(i + 1) * batch]) for i in range(steps_per_epoch)]
        nxt = pool.submit(lambda b: cache[b], batches[0])
        t0, run = time.perf_counter(), 0.0
        for s, rows in enumerate(tqdm(batches, desc=f"lora epoch {epoch + 1}", mininterval=10)):
            imgs = nxt.result()
            if s + 1 < len(batches):
                nxt = pool.submit(lambda b: cache[b], batches[s + 1])
            x = augment(uint8_to_clip_input(imgs, device), gen)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                iv = F.normalize(_feat(model.get_image_features(pixel_values=x)).float(), dim=-1)
                tv = F.normalize(_feat(model.get_text_features(input_ids=ids[rows].to(device),
                                                               attention_mask=mask[rows].to(device))).float(), dim=-1)
            logits = scale * iv @ tv.T
            labels = torch.arange(len(rows), device=device)
            loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run += float(loss)
            curve.append(float(loss))
        log(f"epoch {epoch + 1}: mean loss {run / steps_per_epoch:.4f} ({time.perf_counter() - t0:.0f}s)")
    after = image_text_recall(model, cache, hold, ids, mask, device)
    log(f"holdout image->text after LoRA: {after}")
    merged = model.merge_and_unload()
    return merged, {"before": before, "after": after, "loss_curve": curve, "trainable_params": trainable,
                    "holdout_items": int(n_hold), "train_items": int(len(train)), "epochs": epochs,
                    "batch": batch, "lr": lr, "rank": rank, "alpha": alpha}


@torch.no_grad()
def encode_with(model, cache: np.ndarray, has_image: np.ndarray, device: torch.device, batch: int = 512) -> np.ndarray:
    model.eval()
    out = np.zeros((cache.shape[0], 512), dtype=np.float32)
    idx = np.flatnonzero(has_image)
    for s in tqdm(range(0, len(idx), batch), desc="encode lora", mininterval=10):
        r = idx[s:s + batch]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = _feat(model.get_image_features(pixel_values=uint8_to_clip_input(cache[r], device)))
        out[r] = F.normalize(f.float(), dim=-1).cpu().numpy()
    return out
