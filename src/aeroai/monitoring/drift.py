"""Feature drift via Population Stability Index (PSI) with a data-calibrated threshold.

A fixed PSI threshold (the usual 0.25) is wrong for daily data: a 60-day window is small and
strongly autocorrelated, so even an undisturbed series routinely shows PSI of 0.2-1.0 against
its own history. The noise level is therefore measured from the history itself: random
`window`-day blocks of the reference are compared against the rest of the reference, and the
95th percentile of those PSIs is that feature's noise threshold. A feature is flagged only when
the current window exceeds it. Drift is declared when at least half of the features are flagged
(they are strongly correlated, so a few flags are expected by chance and mean little).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SKIP = {
    "doy_sin",
    "doy_cos",
    "dow",
    "is_weekend",
    "days_to_diwali",
    "diwali_window",
    "stubble_season",
    "winter",
}


def _psi_arrays(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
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


def psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    return _psi_arrays(reference.to_numpy(dtype=float), current.to_numpy(dtype=float), bins)


def noise_threshold(
    ref: np.ndarray, window: int, n_draws: int = 200, q: float = 0.95, seed: int = 0
) -> float:
    """q-quantile of PSI between random `window`-row blocks of `ref` and the rest of `ref`."""
    n = len(ref)
    if n < window * 3:
        return float("nan")
    rng = np.random.default_rng(seed)
    vals = []
    for s in rng.integers(0, n - window + 1, size=n_draws):
        block = ref[s : s + window]
        rest = np.concatenate([ref[:s], ref[s + window :]])
        vals.append(_psi_arrays(rest, block))
    return float(np.nanquantile(vals, q)) if not np.all(np.isnan(vals)) else float("nan")


def drift_report(
    X: pd.DataFrame,
    recent_days: int = 60,
    season_halfwidth: int = 45,
    share_threshold: float = 0.5,
    seed: int = 0,
) -> dict:
    """Compare the last `recent_days` against the same time of year in earlier years.

    With less than a year of history it falls back to all earlier data, which mixes seasons,
    and says so in the report.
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

    scores, thresholds = {}, {}
    for c in X.columns:
        if c in SKIP:
            continue
        p = _psi_arrays(ref[c].to_numpy(float), cur[c].to_numpy(float))
        t = noise_threshold(ref[c].to_numpy(float), window=len(cur), seed=seed)
        if not (np.isnan(p) or np.isnan(t)):
            scores[c], thresholds[c] = p, t

    ratios = {c: scores[c] / thresholds[c] for c in scores if thresholds[c] > 0}
    flagged = sorted(
        [c for c in scores if scores[c] > thresholds[c]], key=lambda c: -ratios.get(c, 0)
    )
    share = len(flagged) / len(scores) if scores else float("nan")
    return {
        "window_days": recent_days,
        "reference": (
            "same-season earlier years" if use_seasonal else "all earlier data (mixed seasons)"
        ),
        "reference_rows": int(len(ref)),
        "features_scored": len(scores),
        "psi": {c: round(v, 4) for c, v in scores.items()},
        "noise_threshold": {c: round(v, 4) for c, v in thresholds.items()},
        "flagged_features": flagged,
        "share_flagged": round(share, 3) if scores else None,
        "share_threshold": share_threshold,
        "drift_detected": bool(scores) and share >= share_threshold,
    }
