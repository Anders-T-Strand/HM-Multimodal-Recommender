# Reproduce every result in the report, in order. About 5 to 6 hours on an RTX 5090, mostly two-tower training.
# Run from the repo root: powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
$ErrorActionPreference = "Stop"
$py = ".\.venv\Scripts\python.exe"
$env:OPENBLAS_NUM_THREADS = "1"          # implicit's ALS parallelizes itself
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"

function Run([string[]]$cmd) {
    Write-Host "`n>>> $($cmd -join ' ')" -ForegroundColor Cyan
    & $py @cmd
    if ($LASTEXITCODE -ne 0) { throw "failed: $($cmd -join ' ')" }
}

# Phase 0-2: environment, data, split, embeddings
Run @("scripts\check_gpu.py")
Run @("scripts\download_data.py")
Run @("scripts\smoke_test_data.py")
Run @("scripts\build_split.py", "--weeks", "1", "2", "4", "12", "26", "all")
Run @("scripts\check_leaks.py")
Run @("-m", "pytest", "tests", "-q")
Run @("scripts\encode_items.py", "--only", "images", "clip_vitb32", "fashionclip", "sbert")
Run @("scripts\finetune_clip_lora.py")

# Phase 3: baselines (tuned on val, evaluated once on test)
Run @("scripts\run_baselines.py")
# The same baselines on other training windows: the window experiment, and the 1-week ALS used in the final blend.
# The hybrids below need repurchase tuned on each window too.
foreach ($w in "1", "2", "4", "26", "null") {
    Run @("scripts\run_baselines.py", "--set", "split.train_weeks=$w", "--only", "recency_popularity", "repurchase", "als")
}

# Phase 4: hyperparameter sweeps for the full variant, val fold only
Run @("scripts\sweep.py", "--name", "tune_full_a", "--set", "train.max_epochs=4", "train.patience=4", "train.temperature=0.05", "train.lr=1.0e-3",
     "--trials", " ", "train.temperature=0.1", "train.temperature=0.02", "train.lr=3.0e-3", "train.uniform_negatives=8192", "train.logq=false")
Run @("scripts\sweep.py", "--name", "tune_full_b", "--set", "train.temperature=0.1", "train.lr=1.0e-3",
     "--trials", " ", "train.uniform_negatives=8192", "train.temperature=0.2", "train.lr=5.0e-4", "train.batch_size=8192")
# base.yaml already holds the chosen values (temperature 0.1, lr 5e-4, batch 4096, no uniform negatives).

# Phase 5: modality matrix (RQ1-3), three seeds on test
foreach ($c in "full", "content", "id_only", "text_only", "image_only") {
    Run @("scripts\train.py", "--config", "$c.yaml", "--extra-seeds", "43", "44")
}

# Phase 6: RQ4 image encoders, logQ ablation, training-data amount
foreach ($c in "image_only_fashionclip", "full_fashionclip", "image_only_lora", "full_lora", "full_nologq", "full_w4", "full_w26", "full_wall") {
    Run @("scripts\train.py", "--config", "$c.yaml")
}

# Hybrid: repurchase head + model tail
Run @("scripts\run_hybrid.py", "--models", "recency_popularity", "cooccurrence", "als", "full", "content", "id_only")
# The same with each model at its own best window
Run @("scripts\run_hybrid.py", "--set", "split.train_weeks=1", "--models", "als")
Run @("scripts\run_hybrid.py", "--set", "split.train_weeks=26", "--models", "full_w26")
Run @("scripts\run_hybrid.py", "--set", "split.train_weeks=null", "--models", "full_wall")

# Final blend: repurchase head, then 1-week ALS and the two-tower in turn (the best system)
Run @("scripts\run_mix.py", "--als-weeks", "1", "--tt-run", "full_wall", "--tt-weeks", "all")
Run @("scripts\run_mix.py", "--als-weeks", "1", "--tt-run", "full_w26", "--tt-weeks", "26")
foreach ($r in "full", "id_only", "content") {
    Run @("scripts\run_mix.py", "--als-weeks", "1", "--tt-run", $r, "--tt-weeks", "12")
}

# Analysis, tables, figures
Run @("scripts\coldstart_audience.py")
Run @("scripts\error_analysis.py")
Run @("scripts\make_diagram.py")
Run @("scripts\make_report_assets.py")
