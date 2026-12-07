"""Config loading and seeding shared by every entrypoint."""
from __future__ import annotations

import copy
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], val)
        else:
            out[key] = val
    return out


def _apply_override(cfg: dict, assignment: str) -> None:
    """Apply one `a.b.c=value` override. The value is parsed as YAML, so 12, null, true and [1, 2] work."""
    if "=" not in assignment:
        raise ValueError(f"Override must look like key.sub=value, got {assignment!r}")
    dotted, raw_val = assignment.split("=", 1)
    keys = dotted.strip().split(".")
    node = cfg
    for key in keys[:-1]:
        if not isinstance(node.get(key), dict):
            raise KeyError(f"Override {dotted!r}: {key!r} is not a config section")
        node = node[key]
    if keys[-1] not in node:
        raise KeyError(f"Override {dotted!r}: unknown key {keys[-1]!r}")
    node[keys[-1]] = yaml.safe_load(raw_val)


def load_config(path: str | Path = CONFIG_DIR / "base.yaml", overrides: list[str] | None = None) -> dict[str, Any]:
    """Load a YAML config, following `_base_` inheritance, then apply CLI-style overrides."""
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = CONFIG_DIR / path
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base_name = cfg.pop("_base_", None)
    if base_name is not None:
        cfg = _deep_merge(load_config(path.parent / base_name), cfg)
    for assignment in overrides or []:
        _apply_override(cfg, assignment)
    return cfg


def resolve_path(cfg: dict, key: str) -> Path:
    """Resolve cfg['paths'][key] against the repo root."""
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else REPO_ROOT / p


def utf8_console() -> None:
    """Windows consoles default to cp1252, which cannot print polars' table borders."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and torch (CPU and CUDA). Logged by the caller."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
