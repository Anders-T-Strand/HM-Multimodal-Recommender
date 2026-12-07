# Training loop, prediction and the val -> test protocol for the two-tower model.

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from src.features.cache import has_image, load_embedding
from src.models.two_tower import ItemTower, TwoTower, UserTower
from src.retrieval.index import topk
from src.training.data import GPUHistories, build_examples, profile_table
from src.training.loss import sampled_softmax_loss


@dataclass
class TrainLog:
    epochs: list[dict] = field(default_factory=list)
    best_epoch: int = 0
    best_map: float = -1.0


def build_model(cfg: dict, fd, device: torch.device, profile_cards: tuple[int, ...] | None) -> TwoTower:
    m = cfg["model"]
    n_items = fd.items.height
    img = load_embedding(cfg, m["image_encoder"]) if "image" in m["modality"] or m["modality"] in ("content", "full") else None
    txt = load_embedding(cfg, "sbert")
    item = ItemTower(n_items, m["modality"], image_emb=img if img is not None else np.zeros((1, 512), np.float32),
                     text_emb=txt, has_image=has_image(cfg), id_dim=m["id_dim"], hidden=m["hidden_dim"],
                     out_dim=m["item_dim"], dropout=m["dropout"])
    item.set_known_items(fd.items["window_count"].to_numpy() > 0)
    user = UserTower(dim=m["item_dim"], n_layers=m["n_layers"], n_heads=m["n_heads"], history_len=m["history_len"],
                     dropout=m["dropout"], profile_cards=profile_cards if m["use_customer_features"] else None)
    return TwoTower(item, user).to(device)


def retrievable_pool(model: TwoTower, fd) -> np.ndarray:
    """Models without content features cannot represent items they never saw, so they only
    retrieve items with a trained ID (same rule as ALS)."""
    if model.items.has_content:
        return fd.pool
    known = fd.items["window_count"].to_numpy() > 0
    return fd.pool[known[fd.pool]]


@torch.no_grad()
def user_vectors(model: TwoTower, ghist: GPUHistories, profile: torch.Tensor, users: np.ndarray, cutoff: int,
                 history_len: int, use_profile: bool, batch: int = 8192) -> torch.Tensor:
    model.eval()
    out = []
    dev = ghist.device
    for s in range(0, len(users), batch):
        u = torch.as_tensor(users[s:s + batch], device=dev, dtype=torch.long)
        ref = torch.full_like(u, cutoff)
        h, mask, wk = ghist.gather(u, ref, history_len)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model.encode_users(h, mask, wk, profile[u] if use_profile else None).float())
    return torch.cat(out)


@torch.no_grad()
def predict(model: TwoTower, fd, ghist: GPUHistories, profile: torch.Tensor, users: np.ndarray, cfg: dict,
            k: int = 12, backend: str = "torch") -> np.ndarray:
    model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        iv = model.all_item_vectors().float()
    uv = user_vectors(model, ghist, profile, users, fd.fold.cutoff, cfg["model"]["history_len"],
                      cfg["model"]["use_customer_features"])
    return topk(uv, iv, retrievable_pool(model, fd), k=k, backend=backend)


def load_trained(run_fold_dir, fd, device: torch.device):
    """Rebuild a saved model for its own fold: returns (model, cfg, ghist, profile)."""
    import yaml

    from src.data.history import Histories

    cfg = yaml.safe_load((run_fold_dir / "config.yaml").read_text())
    profile, cards = profile_table(fd.customers, device)
    model = build_model(cfg, fd, device, cards)
    model.load_state_dict(torch.load(run_fold_dir / "model.pt", map_location=device))
    model.eval()
    ghist = GPUHistories(Histories.from_past(fd.past, fd.customers.height), device)
    return model, cfg, ghist, profile


def lr_lambda(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return 0.5 * (1 + math.cos(math.pi * progress)) * 0.95 + 0.05


def train_on_fold(cfg: dict, fd, hist, epochs: int, device: torch.device, eval_fn=None, patience: int | None = None,
                  log_prefix: str = "") -> tuple[TwoTower, TrainLog, GPUHistories, torch.Tensor]:
    """Train for `epochs` epochs. If eval_fn is given, call it after each epoch and keep the best state."""
    t, m = cfg["train"], cfg["model"]
    seed = cfg["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    profile, cards = profile_table(fd.customers, device)
    model = build_model(cfg, fd, device, cards)
    ghist = GPUHistories(hist, device)
    ex = build_examples(fd.window, fd.fold.cutoff, fd.items.height, device)
    pool = torch.as_tensor(fd.pool, device=device, dtype=torch.long)

    bs = t["batch_size"]
    steps_per_epoch = len(ex) // bs
    total = steps_per_epoch * t["max_epochs"]  # schedule length is fixed by max_epochs on both folds
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, t["warmup_steps"], total))
    id_drop = m["id_dropout"] if model.items.has_content else 0.0
    n_neg = t["uniform_negatives"]
    log_q_neg = math.log(n_neg / len(fd.pool)) if (n_neg and t["logq"]) else None
    gen = torch.Generator(device=device).manual_seed(seed)

    log = TrainLog()
    best_state = None
    bad = 0
    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.perf_counter()
        perm = torch.randperm(len(ex), device=device, generator=gen)
        total_loss = torch.zeros((), device=device)
        for s in range(steps_per_epoch):
            b = perm[s * bs:(s + 1) * bs]
            users, items, ref = ex.users[b], ex.items[b], ex.ref_days[b]
            h, mask, wk = ghist.gather(users, ref, m["history_len"])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                u = model.encode_users(h, mask, wk, profile[users] if m["use_customer_features"] else None, id_drop)
                v = model.items(items, id_drop)
                v_neg = neg = None
                if n_neg:
                    neg = pool[torch.randint(0, len(pool), (n_neg,), device=device, generator=gen)]
                    v_neg = model.items(neg, id_drop)
            log_q = (ex.log_freq[items] + math.log(bs)) if t["logq"] else None
            loss = sampled_softmax_loss(u.float(), v.float(), items, t["temperature"], log_q,
                                        v_neg.float() if v_neg is not None else None, neg, log_q_neg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total_loss += loss.detach()
        rec = {"epoch": epoch, "train_loss": float(total_loss) / steps_per_epoch,
               "lr": sched.get_last_lr()[0], "seconds": round(time.perf_counter() - t0, 1)}
        if eval_fn is not None:
            metrics = eval_fn(model, ghist, profile)
            rec.update({f"val_{k}": v for k, v in metrics.items()})
            if metrics["map"] > log.best_map:
                log.best_map, log.best_epoch, bad = metrics["map"], epoch, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
        log.epochs.append(rec)
        print(f"{log_prefix}epoch {epoch:>2}  loss {rec['train_loss']:.4f}  "
              + (f"val MAP@12 {rec['val_map']:.5f}  R@12 {rec['val_recall']:.4f}  cov {rec['val_coverage']:.3f}  "
                 if eval_fn else "") + f"({rec['seconds']}s)", flush=True)
        if eval_fn is not None and patience is not None and bad >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    if eval_fn is None:
        log.best_epoch = epochs
    return model, log, ghist, profile
