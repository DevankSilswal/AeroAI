"""Config loading. Paths in config are relative to the project root."""

from __future__ import annotations

import os
from pathlib import Path

import yaml


def _find_root() -> Path:
    """Project root: AEROAI_PROJECT_ROOT if set, else the source checkout, else the cwd.

    When the package is pip-installed (e.g. in the Docker image) `__file__` lives in
    site-packages, so the checkout-relative guess is wrong; then use the working directory.
    """
    env = os.environ.get("AEROAI_PROJECT_ROOT")
    if env:
        return Path(env).resolve()
    here = Path(__file__).resolve().parents[2]
    if (here / "configs" / "config.yaml").exists():
        return here
    return Path.cwd().resolve()


ROOT = _find_root()


def load_config(path: str | os.PathLike | None = None) -> dict:
    path = Path(path or os.environ.get("AEROAI_CONFIG", ROOT / "configs" / "config.yaml"))
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def resolve(cfg: dict, key: str) -> Path:
    """Resolve a path from cfg['paths'] against the project root."""
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else ROOT / p
