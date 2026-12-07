"""Save and load evaluation results so tables and figures never need a rerun.

runs/<group>/<name>/<fold_tag>/
    metrics.json    summary metrics (with CIs)
    per_user.npz    per-user arrays for paired bootstraps
    recs.npy        [U, k] recommendations aligned with the fold's sorted eval users
    params.json     the parameters that produced them
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.utils import resolve_path


def run_dir(cfg: dict, group: str, name: str, fold_tag: str) -> Path:
    return resolve_path(cfg, "runs") / group / name / fold_tag


def save_result(cfg: dict, group: str, name: str, fold_tag: str, summary: dict, per_user: dict,
                recs: np.ndarray, params: dict | None = None) -> Path:
    d = run_dir(cfg, group, name, fold_tag)
    d.mkdir(parents=True, exist_ok=True)
    (d / "metrics.json").write_text(json.dumps(summary, indent=1))
    np.savez_compressed(d / "per_user.npz", **{k.replace(":", "__").replace("@", "_at_"): v for k, v in per_user.items()})
    np.save(d / "recs.npy", recs.astype(np.int32))
    (d / "params.json").write_text(json.dumps(params or {}, indent=1, default=str))
    return d


def load_metrics(cfg: dict, group: str, name: str, fold_tag: str) -> dict:
    return json.loads((run_dir(cfg, group, name, fold_tag) / "metrics.json").read_text())


def load_per_user(cfg: dict, group: str, name: str, fold_tag: str) -> dict[str, np.ndarray]:
    z = np.load(run_dir(cfg, group, name, fold_tag) / "per_user.npz")
    return {k.replace("__", ":").replace("_at_", "@"): z[k] for k in z.files}


def fmt_ci(m: dict, key: str, scale: float = 1.0, digits: int = 4) -> str:
    v = m[key] * scale
    if f"{key}_lo" in m:
        return f"{v:.{digits}f} [{m[key + '_lo'] * scale:.{digits}f}, {m[key + '_hi'] * scale:.{digits}f}]"
    return f"{v:.{digits}f}"
