"""Demo app: what each tower recommends, and who sees a brand-new article.

    python app/demo.py            # opens http://127.0.0.1:7860
"""
from __future__ import annotations

import sys
from pathlib import Path

import gradio as gr
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.inference import Recommender  # noqa: E402
from src.utils import load_config  # noqa: E402

MODELS = [("id_only", "ID only (collaborative)"), ("content", "Image + text (content)"),
          ("full", "Image + text + ID (full)")]

cfg = load_config("base.yaml")
rec = Recommender(cfg, [m for m, _ in MODELS])
NAMES = {m: lab for m, lab in MODELS if m in rec.models}


def caption(item: int, bought: set[int] | None = None) -> str:
    a = rec.article(item)
    mark = "✓ bought  " if bought and item in bought else ""
    return f"{mark}{a['prod_name']} · {a['colour_group_name']} {a['product_type_name']}"


def gallery(items: list[int], bought: set[int] | None = None) -> list[tuple[str, str]]:
    out = []
    for it in items:
        p = rec.image(it)
        if p is not None:
            out.append((str(p), caption(it, bought)))
    return out


def example_customers(n_per_segment: int = 4) -> list[str]:
    """Customers from each segment for whom at least one model gets a hit, so the demo shows wins."""
    rng = np.random.default_rng(7)
    picks = []
    users = rec.eval_users
    seg = rec.fd.users["segment"].to_numpy()
    for s in ("new", "dormant", "1-4", "5+"):
        cand = users[seg[users] == s]
        rng.shuffle(cand)
        got = 0
        for u in cand[:400]:
            bought = rec.bought_next_week(int(u))
            if any(any(i in bought for i, _ in rec.recommend(int(u), m, 12)) for m in NAMES):
                picks.append(f"{int(u)}  ({s})")
                got += 1
            if got >= n_per_segment:
                break
    return picks


def show_customer(choice: str, manual: str):
    raw = (manual or "").strip() or (choice or "").split()[0]
    user = rec.user_index(raw)
    bought = rec.bought_next_week(user)
    hist = gallery(rec.history(user, 8))
    outs = [hist]
    summary = [f"**Customer {user}** · segment **{rec.segment(user)}** · bought {len(bought)} item(s) the following week"]
    for m in NAMES:
        items = [i for i, _ in rec.recommend(user, m, 12)]
        hits = sum(i in bought for i in items)
        outs.append(gallery(items, bought))
        summary.append(f"{NAMES[m]}: {hits} hit(s)")
    if not hist:
        summary.append("_No purchase history: the model only has the customer's profile to go on._")
    return ["  \n".join(summary)] + outs


def new_arrival_choices(n: int = 30) -> list[str]:
    """New articles with at least 10 buyers, ordered by how many more buyers the content model finds
    than random targeting would. Each label shows both numbers, so nothing is hidden."""
    df = rec.new_arrivals_bought(min_buyers=10)
    scored = []
    for it, buyers in df.iter_rows():
        res = rec.audience(it, "content") if "content" in NAMES else None
        hits = res[1] if res else 0
        expected = buyers * 1000 / len(rec.eval_users)
        scored.append((hits / max(expected, 1e-9), it, buyers, hits, expected))
    scored.sort(reverse=True)
    out = []
    for lift, it, buyers, hits, expected in scored[:n]:
        a = rec.article(it)
        out.append(f"{it} · {a['prod_name']} ({a['colour_group_name']} {a['product_type_name']}), "
                   f"{buyers} buyers, content model lift {lift:.0f}x")
    return out


def show_new_item(choice: str):
    item = int(choice.split(" · ")[0])
    a = rec.article(item)
    buyers = rec.targets.filter(pl.col("item") == item).height
    text = (f"**{a['prod_name']}** · {a['colour_group_name']} {a['product_type_name']} · "
            f"{a['graphical_appearance_name']}  \n{a['detail_desc'] or ''}  \n"
            f"Never sold before 2020-09-16. Bought by **{buyers}** customers that week. "
            f"Showing it to 1,000 random customers would reach about **{buyers * 1000 / len(rec.eval_users):.1f}** of them.")
    lines, galleries = [], []
    for m in NAMES:
        res = rec.audience(item, m)
        if res is None:
            lines.append(f"- **{NAMES[m]}**: cannot recommend it at all. It has no learned vector for an item it never saw sold.")
            galleries.append([])
            continue
        top, hits = res
        lines.append(f"- **{NAMES[m]}**: of the 1,000 customers it would show this item to first, **{hits}** bought it.")
        u0 = top[0][0]
        galleries.append(gallery(rec.history(u0, 6)))
    img = rec.image(item)
    return [str(img) if img else None, text, "\n".join(lines)] + galleries


with gr.Blocks(title="H&M two-tower demo") as demo:
    gr.Markdown("## H&M fashion recommender: what each modality buys you\n"
                "Models trained on purchases up to 2020-09-15. A ✓ marks items the customer actually bought "
                "in the week of 2020-09-16.")
    with gr.Tab("Recommend for a customer"):
        with gr.Row():
            pick = gr.Dropdown(example_customers(), label="Example customers (index and segment)")
            manual = gr.Textbox(label="...or any customer index / customer_id")
            go = gr.Button("Recommend", variant="primary")
        summary = gr.Markdown()
        hist_g = gr.Gallery(label="Recent purchases (newest first)", columns=8, height=220)
        model_g = []
        with gr.Row():
            for m in NAMES:
                with gr.Column():
                    model_g.append(gr.Gallery(label=NAMES[m], columns=3, height=560))
        go.click(show_customer, [pick, manual], [summary, hist_g] + model_g)
    with gr.Tab("Cold start: a new arrival"):
        item_pick = gr.Dropdown(new_arrival_choices(), label="Articles first sold in the test week")
        go2 = gr.Button("Who would see it?", variant="primary")
        with gr.Row():
            item_img = gr.Image(label="Article", height=320)
            with gr.Column():
                item_txt = gr.Markdown()
                aud_txt = gr.Markdown()
        aud_g = []
        with gr.Row():
            for m in NAMES:
                aud_g.append(gr.Gallery(label=f"{NAMES[m]}: recent purchases of its #1 customer", columns=3, height=260))
        go2.click(show_new_item, [item_pick], [item_img, item_txt, aud_txt] + aud_g)

if __name__ == "__main__":
    demo.launch(allowed_paths=[str(rec.raw)])
