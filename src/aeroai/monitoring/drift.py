"""Feature drift via Population Stability Index (PSI).

Rule of thumb: <0.1 ok, 0.1-0.25 watch, >0.25 drift.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    ref = reference.dropna().to_numpy(dtype=float)
    cur = current.dropna().to_numpy(dtype=float)
    if len(ref) < bins * 5 or len(cur) < 10:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def drift_report(X: pd.DataFrame, recent_days: int = 60, threshold: float = 0.25,
                 season_halfwidth: int = 45) -> dict:
    """Compare the last `recent_days` against the *same time of year* in earlier years.

    Comparing winter against the whole year flags everything as drift. When less than one full
    year of history exists we fall back to all earlier data and say so in the report.
    """
    cut = X.index.max() - pd.Timedelta(days=recent_days)
    cur = X[X.index > cut]
    before = X[X.index <= cut]

    center = cur.index[len(cur) // 2].day_of_year
    dist = np.abs(before.index.day_of_year - center)
    dist = np.minimum(dist, 365 - dist)
    same_season = before[dist <= season_halfwidth + recent_days // 2]
    history_days = (before.index.max() - before.index.min()).days if len(before) else 0
    use_seasonal = history_days >= 365 and len(same_season) >= 100
    ref = same_season if use_seasonal else before

    skip = {"doy_sin", "doy_cos", "dow", "days_to_diwali", "diwali_window",
            "stubble_season", "winter"}
    scores = {c: psi(ref[c], cur[c]) for c in X.columns if c not in skip}
    valid = {k: v for k, v in scores.items() if not np.isnan(v)}
    drifted = sorted([k for k, v in valid.items() if v > threshold], key=lambda k: -valid[k])
    return {
        "window_days": recent_days,
        "threshold": threshold,
        "reference": "same-season earlier years" if use_seasonal else "all earlier data (seasonal)",
        "reference_rows": int(len(ref)),
        "psi": {k: round(v, 4) for k, v in valid.items()},
        "max_psi": round(max(valid.values()), 4) if valid else None,
        "drifted_features": drifted,
        "drift_detected": bool(drifted),
    }
