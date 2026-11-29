"""Config loading. Paths in config are relative to the project root."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(os.environ.get("AEROAI_PROJECT_ROOT", Path(__file__).resolve().parents[2])).resolve()


def load_config(path: str | os.PathLike | None = None) -> dict:
    path = Path(path or os.environ.get("AEROAI_CONFIG", ROOT / "configs" / "config.yaml"))
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def resolve(cfg: dict, key: str) -> Path:
    """Resolve a path from cfg['paths'] against the project root."""
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else ROOT / p
