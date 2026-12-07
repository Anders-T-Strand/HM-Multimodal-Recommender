# Runs every GPU experiment after the sweeps, strictly one at a time, logging each job to runs/logs/.
# A failed job is logged and the queue moves on. Used to produce the report's results.
#   powershell -ExecutionPolicy Bypass -File scripts\queue_experiments.ps1
$py = ".\.venv\Scripts\python.exe"
$env:OPENBLAS_NUM_THREADS = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:PYTHONUNBUFFERED = "1"
New-Item -ItemType Directory -Force runs\logs | Out-Null
$status = "runs\logs\queue_status.txt"
"queue started $(Get-Date -Format s)" | Out-File -Encoding utf8 $status

$jobs = @(
    @("lora", "scripts\finetune_clip_lora.py"),
    @("full", "scripts\train.py --config full.yaml --extra-seeds 43 44"),
    @("content", "scripts\train.py --config content.yaml --extra-seeds 43 44"),
    @("id_only", "scripts\train.py --config id_only.yaml --extra-seeds 43 44"),
    @("text_only", "scripts\train.py --config text_only.yaml --extra-seeds 43 44"),
    @("image_only", "scripts\train.py --config image_only.yaml --extra-seeds 43 44"),
    @("hybrid", "scripts\run_hybrid.py --models recency_popularity cooccurrence als full content id_only"),
    @("full_nologq", "scripts\train.py --config full_nologq.yaml"),
    @("image_only_fashionclip", "scripts\train.py --config image_only_fashionclip.yaml"),
    @("image_only_lora", "scripts\train.py --config image_only_lora.yaml"),
    @("full_fashionclip", "scripts\train.py --config full_fashionclip.yaml"),
    @("full_lora", "scripts\train.py --config full_lora.yaml"),
    @("full_w4", "scripts\train.py --config full_w4.yaml"),
    @("full_w26", "scripts\train.py --config full_w26.yaml"),
    @("assets", "scripts\make_report_assets.py"),
    @("errors", "scripts\error_analysis.py"),
    @("full_wall", "scripts\train.py --config full_wall.yaml")
)
foreach ($j in $jobs) {
    $name, $cmd = $j
    $log = "runs\logs\$name.log"
    "$(Get-Date -Format s) START $name" | Out-File -Append -Encoding utf8 $status
    $p = Start-Process -FilePath $py -ArgumentList $cmd -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput $log -RedirectStandardError "runs\logs\$name.err"
    $state = if ($p.ExitCode -eq 0) { "DONE" } else { "FAILED($($p.ExitCode))" }
    "$(Get-Date -Format s) $state $name" | Out-File -Append -Encoding utf8 $status
}
"queue finished $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 $status
