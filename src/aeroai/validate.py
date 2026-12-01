"""Data quality gates for the hourly dataset. Hard errors stop the pipeline."""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from aeroai.timeutil import assess_freshness, latest_complete_hour, now_ist, to_ist_naive

PLAUSIBLE = {  # (min, max) physically plausible hourly values; CO in mg/m3
    "PM2.5": (0, 1500),
    "PM10": (0, 2500),
    "NO2": (0, 1000),
    "SO2": (0, 2000),
    "CO": (0, 50),
    "Ozone": (0, 1000),
    "NH3": (0, 2400),
    "AT": (-30, 55),
    "RH": (0, 100),
    "WS": (0, 60),
    "BP": (400, 1100),  # mmHg or hPa; keep one unit per dataset
    "SR": (0, 1500),
}
KEY_POLLUTANTS = ["PM2.5", "PM10"]


class DataQualityError(RuntimeError):
    pass


def solar_peak_hour(df: pd.DataFrame) -> int | None:
    """Hour of day at which mean solar radiation peaks (None if too little SR data)."""
    if "SR" not in df:
        return None
    s = df["SR"].dropna()
    if len(s) < 1000:
        return None
    return int(s.groupby(s.index.hour).mean().idxmax())


def validate_hourly(
    df: pd.DataFrame,
    max_missing_pct: float = 40.0,
    max_stale_days: int = 3,
    now: datetime | pd.Timestamp | str | None = None,
    reject_future: bool = True,
) -> dict:
    errors: list[str] = []
    warnings: list[str] = []

    if df.empty:
        raise DataQualityError("hourly dataset is empty")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise DataQualityError("index must be a DatetimeIndex")

    n_dupes = int(df.index.duplicated().sum())
    if n_dupes:
        raise DataQualityError(f"{n_dupes} duplicate timestamps")

    cur_ist = now_ist(now)
    max_ts = pd.Timestamp(df.index.max())
    if reject_future and max_ts > (to_ist_naive(cur_ist) + pd.Timedelta(hours=1)):
        errors.append(
            f"future timestamps detected: newest={max_ts} > current_ist={to_ist_naive(cur_ist)}"
        )

    full = pd.date_range(df.index.min().floor("h"), df.index.max().ceil("h"), freq="h")
    missing_slots = len(full) - df.index.nunique()
    gap_pct = 100 * missing_slots / len(full)
    if gap_pct > 20:
        warnings.append(f"{gap_pct:.1f}% of hourly slots absent")

    cols = {}
    out_of_range_total = 0
    for c in df.columns:
        s = df[c]
        miss = 100 * (1 - s.reindex(full).notna().mean())
        entry = {"missing_pct": round(float(miss), 2)}
        if c in PLAUSIBLE:
            lo, hi = PLAUSIBLE[c]
            bad = int(((s < lo) | (s > hi)).sum())
            entry["out_of_range"] = bad
            out_of_range_total += bad
            if bad / max(len(s), 1) > 0.01:
                errors.append(f"{c}: {bad} values outside plausible range [{lo},{hi}]")
            elif bad > 0:
                warnings.append(f"{c}: {bad} out-of-range reading(s) outside [{lo},{hi}]")
        if c in KEY_POLLUTANTS and miss > max_missing_pct:
            errors.append(f"{c}: {miss:.1f}% missing (limit {max_missing_pct}%)")
        cols[c] = entry

    if not any(c in df.columns for c in KEY_POLLUTANTS):
        errors.append("no PM2.5/PM10 column present")
    if "CO" in df and df["CO"].quantile(0.99) > 40:
        warnings.append("CO 99th percentile > 40: values may be in ug/m3 instead of mg/m3")

    peak = solar_peak_hour(df)
    if peak is not None and not 10 <= peak <= 14:
        errors.append(
            f"timestamps look shifted: solar radiation peaks at {peak}:00 (expected ~12:00 local)"
        )

    comp_hour = latest_complete_hour(df)
    freshness = assess_freshness(
        latest_observation=max_ts,
        latest_complete=comp_hour,
        now=cur_ist,
        max_stale_days=max_stale_days,
    )
    for w in freshness["warnings"]:
        if w not in warnings and not freshness["is_future"]:
            warnings.append(w)

    report = {
        "timezone": "Asia/Kolkata",
        "solar_peak_hour": peak,
        "rows": int(len(df)),
        "duplicate_timestamps": n_dupes,
        "out_of_range_total": out_of_range_total,
        "start": str(df.index.min()),
        "end": str(df.index.max()),
        "latest_complete_hour": str(comp_hour) if comp_hour is not None else None,
        "current_time_ist": freshness["current_time_ist"],
        "latest_observation_ist": freshness["latest_observation_ist"],
        "latest_complete_hour_ist": freshness["latest_complete_hour_ist"],
        "data_age_days": freshness["data_age_days"],
        "data_age_hours": freshness["data_age_hours"],
        "freshness_status": freshness["freshness_status"],
        "is_stale": freshness["is_stale"],
        "missing_hour_slots": int(missing_slots),
        "columns": cols,
        "errors": errors,
        "warnings": warnings,
        "ok": not errors,
    }
    if errors:
        raise DataQualityError("; ".join(errors))
    return report
