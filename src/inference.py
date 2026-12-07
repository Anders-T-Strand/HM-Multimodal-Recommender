"""Inference API used by scripts/recommend.py and the demo app.

Loads trained two-tower runs for one fold (default: test, so recommendations use everything up
to 2020-09-15 and can be checked against what customers actually bought in the following week).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch

from src.data.history import Histories
from src.data.load import image_path
from src.data.split import load_fold, load_transactions
from src.eval.runs import run_dir
from src.training.data import GPUHistories, profile_table
from src.training.train import build_model, retrievable_pool, user_vectors
from src.utils import resolve_path


@dataclass
class LoadedModel:
    name: str
    model: torch.nn.Module
    cfg: dict
    item_vecs: torch.Tensor
    pool: np.ndarray


class Recommender:
    def __init__(self, cfg: dict, models: list[str], fold: str = "test", device: str = "cuda"):
        import yaml

        self.cfg = cfg
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.fd = load_fold(cfg, fold, load_transactions(cfg))
        self.raw = resolve_path(cfg, "raw")
        self.articles = self.fd.articles
        self.customers = self.fd.customers
        self.hist = Histories.from_past(self.fd.past, self.customers.height)
        self.ghist = GPUHistories(self.hist, self.device)
        self.profile, cards = profile_table(self.customers, self.device)
        self.targets = self.fd.targets
        self.eval_users = self.fd.eval_users
        self.models: dict[str, LoadedModel] = {}
        for name in models:
            d = run_dir(cfg, "two_tower", f"{name}_s{cfg['seed']}", self.fd.fold.tag)
            if not (d / "model.pt").exists():
                continue
            mcfg = yaml.safe_load((d / "config.yaml").read_text())
            m = build_model(mcfg, self.fd, self.device, cards)
            m.load_state_dict(torch.load(d / "model.pt", map_location=self.device))
            m.eval()
            with torch.no_grad(), torch.autocast(self.device.type, dtype=torch.bfloat16):
                iv = m.all_item_vectors().float()
            self.models[name] = LoadedModel(name, m, mcfg, iv, retrievable_pool(m, self.fd))
        self._user_cache: dict[str, torch.Tensor] = {}

    # -- lookups -------------------------------------------------------------------------
    def user_index(self, customer: str | int) -> int:
        if isinstance(customer, (int, np.integer)) or str(customer).isdigit():
            return int(customer)
        hit = self.customers.filter(pl.col("customer_id") == customer)
        if hit.height == 0:
            raise KeyError(f"unknown customer_id {customer}")
        return int(hit["user"][0])

    def article(self, item: int) -> dict:
        return self.articles.row(int(item), named=True)

    def image(self, item: int) -> Path | None:
        p = image_path(self.raw, self.article(item)["article_id"])
        return p if p.exists() else None

    def history(self, user: int, n: int = 12) -> list[int]:
        s, e = self.hist.offsets[user], self.hist.offsets[user + 1]
        return self.hist.items[s:e][::-1][:n].tolist()  # newest first

    def bought_next_week(self, user: int) -> set[int]:
        return set(self.targets.filter(pl.col("user") == user)["item"].to_list())

    def segment(self, user: int) -> str:
        return self.fd.users["segment"][user]

    # -- recommendations -----------------------------------------------------------------
    @torch.no_grad()
    def _user_vec(self, lm: LoadedModel, users: np.ndarray) -> torch.Tensor:
        return user_vectors(lm.model, self.ghist, self.profile, users, self.fd.fold.cutoff,
                            lm.cfg["model"]["history_len"], lm.cfg["model"]["use_customer_features"])

    @torch.no_grad()
    def recommend(self, user: int, model: str, k: int = 12) -> list[tuple[int, float]]:
        lm = self.models[model]
        uv = self._user_vec(lm, np.array([user]))
        pool = torch.as_tensor(lm.pool, device=self.device)
        scores = (uv @ lm.item_vecs[pool].T)[0]
        top = scores.topk(k)
        return [(int(lm.pool[i]), float(s)) for s, i in zip(top.values.tolist(), top.indices.tolist())]

    @torch.no_grad()
    def audience(self, item: int, model: str, n: int = 8) -> tuple[list[tuple[int, float]], int] | None:
        """Which evaluated customers rank this item highest, and how many of the top 1,000 actually bought it."""
        lm = self.models[model]
        if item not in set(lm.pool.tolist()):
            return None
        if model not in self._user_cache:
            self._user_cache[model] = self._user_vec(lm, self.eval_users)
        s = self._user_cache[model] @ lm.item_vecs[item]
        top = s.topk(1000)
        users = self.eval_users[top.indices.cpu().numpy()]
        buyers = set(self.targets.filter(pl.col("item") == item)["user"].to_list())
        hits = sum(1 for u in users if int(u) in buyers)
        return [(int(u), float(v)) for u, v in zip(users[:n], top.values[:n].tolist())], hits

    def new_arrivals_bought(self, min_buyers: int = 5) -> pl.DataFrame:
        """Items never sold before the cutoff that customers bought in the target week."""
        new = self.fd.items.filter(pl.col("status") == "new").select("item")
        return (self.targets.join(new, on="item").group_by("item").len().rename({"len": "buyers"})
                .filter(pl.col("buyers") >= min_buyers).sort("buyers", descending=True))
