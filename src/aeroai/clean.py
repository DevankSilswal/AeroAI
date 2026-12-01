"""Optional sensor-fault cleaning, applied to the hourly frame before daily AQI is built.

Three patterns found by manual audit of this station's history, none of which the basic
plausible-range check in validate.py catches because every value is individually in range:
  * flatline    - a sensor stuck reporting the exact same reading for many hours in a row
                  (seen on BP: 800.00 mmHg unchanged for 358 h; on WS: 0.00 m/s for up to 88 h).
  * saturation  - a reading pinned at the sensor's maximum, e.g. PM10 reported as exactly 1000.
  * long gap    - already-missing data is not re-flagged here, only reported, since ingest's
                  missing-hours check already handles it.
This is OFF by default (quality.cleaning.enabled: false). Turning it on changes the AQI history
and therefore the model, so compare gate results with and without it before keeping it on.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from aeroai.validate import PLAUSIBLE


def _flatline_mask(s: pd.Series, min_hours: int) -> pd.Series:
    """Flag identical readings only across uninterrupted hourly timestamps."""
    if not isinstance(s.index, pd.DatetimeIndex):
        raise TypeError("Flatline cleaning requires a DatetimeIndex.")

    if not s.index.is_monotonic_increasing or s.index.has_duplicates:
        raise ValueError("Timestamps must be sorted and unique.")

    values = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(values)

    same_as_prev = np.zeros(len(values), dtype=bool)

    if len(values) > 1:
        consecutive_hour = s.index.to_series().diff().eq(pd.Timedelta(hours=1)).to_numpy()[1:]

        same_as_prev[1:] = valid[1:] & valid[:-1] & (values[1:] == values[:-1]) & consecutive_hour

    run_id = np.cumsum(~same_as_prev)
    counts = np.bincount(run_id)
    run_lengths = counts[run_id]

    mask = valid & (run_lengths >= int(min_hours))

    return pd.Series(mask, index=s.index)


def _saturation_mask(s: pd.Series, cap: float, atol: float = 1e-6) -> pd.Series:
    return s >= (cap - atol)


def clean_hourly(hourly: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Returns (cleaned_frame, report). Flagged readings are set to NaN, not interpolated -
    the daily AQI and feature code already handle missing hours via the existing quality
    thresholds, so making up a value here would hide the fault instead of removing it."""
    c = cfg["quality"]["cleaning"]
    out = hourly.copy()
    report: dict = {"flatline": {}, "saturation": {}, "out_of_range": {}}

    for col, (lo, hi) in PLAUSIBLE.items():
        if col not in out:
            continue
        vals = pd.to_numeric(out[col], errors="coerce")
        mask = (vals < lo) | (vals > hi)
        n = int(mask.sum())
        if n:
            report["out_of_range"][col] = {"hours_removed": n, "min": lo, "max": hi}
            out.loc[mask, col] = np.nan

    for col, min_hours in c.get("flatline_columns", {}).items():
        if col not in out:
            continue
        mask = _flatline_mask(out[col], min_hours)
        n = int(mask.sum())
        if n:
            run_lengths = mask.astype(int).groupby((~mask).cumsum()).sum()
            report["flatline"][col] = {
                "hours_removed": n,
                "longest_run_hours": int(run_lengths.max()),
                "min_hours_threshold": min_hours,
            }
            out.loc[mask, col] = np.nan

    for col, cap in c.get("saturation_caps", {}).items():
        if col not in out:
            continue
        mask = _saturation_mask(out[col], cap)
        n = int(mask.sum())
        if n:
            report["saturation"][col] = {"hours_removed": n, "cap": cap}
            out.loc[mask, col] = np.nan

    report["rows"] = int(len(out))
    flat_n = sum(v["hours_removed"] for v in report["flatline"].values())
    sat_n = sum(v["hours_removed"] for v in report["saturation"].values())
    oor_n = sum(v["hours_removed"] for v in report["out_of_range"].values())
    report["total_cells_removed"] = flat_n + sat_n + oor_n
    return out, report
