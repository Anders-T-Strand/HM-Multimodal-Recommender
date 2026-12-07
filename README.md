# Where does multimodality pay off? A segment-level study of a two-tower fashion recommender (H&M)

Solo Deep Learning semester project. A two-tower retrieval model (frozen CLIP image features, SBERT text features, learned item IDs, and a Transformer over purchase history) is the instrument. The question is *where* each modality earns its place: by customer and item segment, for cold-start items, and beyond plain accuracy. The answer is measured against six non-deep baselines under a strict leak-free time split.

## Results in brief

Test week 2020-09-16 to 22, 68,984 customers, 95% bootstrap CIs. Each model uses the training window chosen on validation. Two-tower rows are seed 42.

| Model | Training window | MAP@12 | Recall@12 |
|---|---|---|---|
| Repurchase, then ALS and two-tower mixed | ALS 1 wk, two-tower all | **0.0304** [0.0295, 0.0314] | 0.0683 |
| Repurchase, then ALS | 1 wk | 0.0295 [0.0286, 0.0304] | 0.0608 |
| Repurchase (own recent purchases) | n/a | 0.0271 [0.0262, 0.0280] | 0.0553 |
| ALS | 1 wk | 0.0248 [0.0239, 0.0256] | 0.0566 |
| Two-tower: image + text + ID | all history | 0.0174 [0.0169, 0.0181] | 0.0485 |
| Two-tower: image + text + ID | 12 wk | 0.0158 [0.0152, 0.0164] | 0.0445 |
| ALS | 12 wk | 0.0162 [0.0155, 0.0169] | 0.0413 |
| Recency popularity | 12 wk | 0.0095 [0.0091, 0.0100] | 0.0276 |

- **Accuracy:** at the same 12-week window the two-tower ties ALS. But ALS is best on just the last week, and then it beats the best two-tower by +0.0073 MAP@12, mostly by re-recommending recent purchases. The two-tower is the better model for articles a customer has not bought before (3.6% hit rate against 2.2%). The best system puts repurchase first and mixes ALS and the two-tower after it. The two-tower's share is +0.0009 MAP@12, significant.
- **Modalities:** image and text add a small, significant gain over IDs (+0.0009 MAP@12). The gain is twice as large on patterned articles as on plain ones. Text alone beats image alone.
- **Cold start:** for brand-new articles, the image + text tower finds buyers about 6× better than random targeting (AUC 0.69). ID-only models and ALS cannot score them at all. IDs overtake content once an article has sold about 100–250 times in 12 weeks.
- **Beyond accuracy:** multimodality does not raise coverage. The logQ correction does: turning it off gives 5× coverage at a 76% MAP cost.
- **Image encoder (RQ4):** FashionCLIP improves the image-only model by 26%, and LoRA-adapted CLIP by 11%. Inside the full model, neither matters.

## Setup

Tested on Windows 11, Python 3.12, an RTX 5090 (32 GB) and 32 GB RAM. The 5090 (sm_120) needs a CUDA 12.8+ PyTorch build, so torch comes from the cu130 index.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe scripts\check_gpu.py
```

## Data

The dataset is not in this repo (about 32 GB). It comes from the Kaggle competition [H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations). You need a Kaggle account, the competition rules accepted on its page, and CLI credentials (`.venv\Scripts\kaggle.exe auth login`, or a token in `~/.kaggle/access_token`).

```powershell
.\.venv\Scripts\python.exe scripts\download_data.py        # 28.7 GB zip, extracted into data/raw
.\.venv\Scripts\python.exe scripts\smoke_test_data.py
```

A passing smoke test reports 31,788,324 transactions from 2018-09-20 to 2020-09-22, 1,371,980 customers, and 105,542 articles, of which 105,100 have an image.

## Reproducing the results

`scripts/run_all.ps1` runs everything below in order (about 5 to 6 hours on the machine above, most of it two-tower training). Each step can also be run on its own:

| Step | Command | Output |
|---|---|---|
| Split, segments, leak check | `scripts\build_split.py --weeks 1 2 4 12 26 all` then `scripts\check_leaks.py` | `data/processed/` |
| Image cache + frozen embeddings | `scripts\encode_items.py --only images clip_vitb32 fashionclip sbert` | `data/cache/` |
| LoRA-adapted CLIP (RQ4) | `scripts\finetune_clip_lora.py` | `data/cache/emb_clip_lora.npy`, `runs/lora/` |
| Baselines | `scripts\run_baselines.py` | `runs/baselines/` |
| Baselines on other windows | `scripts\run_baselines.py --set split.train_weeks=1 --only recency_popularity repurchase als`, then the same with 2, 4, 26 and `null` (all history) | `runs/baselines/` |
| Hyperparameter sweep (val only) | `scripts\sweep.py ...` (exact calls in `run_all.ps1`) | `runs/sweeps/` |
| Two-tower, one config | `scripts\train.py --config full.yaml --extra-seeds 43 44` | `runs/two_tower/` |
| Hybrid (repurchase + model) | `scripts\run_hybrid.py` | `runs/hybrid/` |
| Hybrid at each model's best window | `scripts\run_hybrid.py --set split.train_weeks=1 --models als`, and likewise `26` with `full_w26` and `null` with `full_wall` | `runs/hybrid/` |
| Final blend (best system) | `scripts\run_mix.py --als-weeks 1 --tt-run full_wall --tt-weeks all` (other tails in `run_all.ps1`) | `runs/hybrid/repurchase+als+full_wall/` |
| Tables and figures | `scripts\make_report_assets.py` | `reports/tables/`, `reports/figures/` |

Every experiment has its own config in `configs/`. They inherit `base.yaml` and change only what the experiment varies:

| Config | Experiment |
|---|---|
| `image_only`, `text_only`, `id_only`, `content`, `full` | RQ1–3 modality matrix |
| `image_only_fashionclip`, `full_fashionclip`, `image_only_lora`, `full_lora` | RQ4 image encoders |
| `full_nologq` | logQ ablation |
| `full_w4`, `full_w26`, `full_wall` | amount of training data |

Any script that takes `--set` accepts dotted overrides, for example `--set train.temperature=0.1 model.modality=text_only`.

**Protocol.** Each two-tower run trains on the validation fold with early stopping on val MAP@12. It is then retrained from scratch on the test fold (window rolled forward one week) for the chosen number of epochs, and evaluated once. Baselines are tuned the same way. The test fold is never used for any choice.

## Inference and demo

```powershell
.\.venv\Scripts\python.exe scripts\recommend.py --random --model full id_only content
.\.venv\Scripts\python.exe app\demo.py     # opens http://127.0.0.1:7860
```

The demo has two tabs. One shows a customer's recent purchases next to the top 12 from the ID-only, image+text and full models, with a check on the items they really bought the next week. The other picks an article that had never sold before and shows who each model would recommend it to. Both need trained runs in `runs/two_tower/`.

## Layout

```
configs/      one YAML per experiment, all inheriting base.yaml
src/data/     raw loading, parquet preprocessing, folds, segments, purchase histories
src/features/ image cache, frozen encoders, LoRA fine-tune of CLIP
src/models/   two-tower model, baselines, repurchase hybrid
src/training/ GPU data pipeline, sampled softmax with logQ, training loop
src/retrieval/FAISS and GPU top-k
src/eval/     metrics, bootstrap CIs, saved runs, tables and figures
src/inference.py  loading trained runs for recommend.py and the demo
scripts/      entrypoints
app/          Gradio demo
tests/        unit tests (pytest)
reports/      tables and figures written by make_report_assets.py (not committed)
```

Data, caches, runs, checkpoints and generated tables and figures are gitignored. `.\.venv\Scripts\python.exe -m pytest tests` runs the unit tests.
