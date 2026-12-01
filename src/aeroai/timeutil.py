"""Centralized Asia/Kolkata (IST) date, freshness, and forecast target utilities.

All AeroAI timestamps represent Indian Standard Time (Asia/Kolkata, UTC+05:30).
Processed parquet files store tz-naive IST wall-clock timestamps for backwards
compatibility with pandas/pyarrow indexing; this module converts consistently
between tz-naive IST indices and tz-aware Asia/Kolkata ISO-8601 strings.
"""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

IST = ZoneInfo("Asia/Kolkata")


def now_ist(now: datetime | pd.Timestamp | str | None = None) -> pd.Timestamp:
    """Return the current (or provided) timestamp in Asia/Kolkata (tz-aware)."""
    if now is None:
        return pd.Timestamp.now(tz=IST)
    ts = pd.Timestamp(now)
    if pd.isna(ts):
        raise ValueError("Invalid timestamp")
    if ts.tzinfo is None:
        return ts.tz_localize(IST)
    return ts.tz_convert(IST)


def to_ist_aware(ts: datetime | pd.Timestamp | str) -> pd.Timestamp:
    """Convert a naive (assumed IST) or tz-aware timestamp to tz-aware Asia/Kolkata."""
    t = pd.Timestamp(ts)
    if pd.isna(t):
        return pd.NaT
    if t.tzinfo is None:
        return t.tz_localize(IST)
    return t.tz_convert(IST)


def to_ist_naive(ts: datetime | pd.Timestamp | str) -> pd.Timestamp:
    """Convert a timestamp to tz-naive IST wall-clock time."""
    t = to_ist_aware(ts)
    if pd.isna(t):
        return pd.NaT
    return t.tz_localize(None)


def format_ist(ts: datetime | pd.Timestamp | str | None) -> str | None:
    """Format a timestamp as an ISO-8601 string in Asia/Kolkata (+05:30)."""
    if ts is None or pd.isna(ts):
        return None
    return to_ist_aware(ts).isoformat()


def latest_complete_hour(hourly: pd.DataFrame) -> pd.Timestamp | None:
    """Return the latest hourly timestamp with at least one valid PM reading."""
    if hourly.empty:
        return None
    pm_cols = [c for c in ("PM2.5", "PM10") if c in hourly.columns]
    if not pm_cols:
        valid = hourly.dropna(how="all")
    else:
        valid = hourly.loc[hourly[pm_cols].notna().any(axis=1)]
    if valid.empty:
        return None
    return pd.Timestamp(valid.index.max())


def assess_freshness(
    latest_observation: datetime | pd.Timestamp | str | None,
    latest_complete: datetime | pd.Timestamp | str | None = None,
    now: datetime | pd.Timestamp | str | None = None,
    max_stale_days: int = 3,
    incomplete_after_hours: int = 36,
) -> dict:
    """Compute IST freshness diagnostics separating system clock from observation clock."""
    cur = now_ist(now)
    if latest_observation is None or pd.isna(latest_observation):
        return {
            "timezone": "Asia/Kolkata",
            "current_time_ist": cur.isoformat(),
            "current_date_ist": str(cur.date()),
            "latest_observation_ist": None,
            "latest_complete_hour_ist": None,
            "data_age_days": None,
            "data_age_hours": None,
            "max_stale_days": int(max_stale_days),
            "freshness_status": "missing",
            "is_stale": True,
            "is_future": False,
            "warnings": ["No observations available"],
        }

    obs = to_ist_aware(latest_observation)
    comp = (
        to_ist_aware(latest_complete)
        if latest_complete is not None and not pd.isna(latest_complete)
        else None
    )

    age_days = int((cur.normalize() - obs.normalize()).days)
    age_hours = round(float((cur - obs).total_seconds() / 3600.0), 2)
    is_future = obs > (cur + pd.Timedelta(minutes=15))
    is_stale = (not is_future) and (age_days > int(max_stale_days))

    warnings: list[str] = []
    if is_future:
        status = "future_invalid"
        warnings.append(
            f"Latest observation timestamp ({obs.isoformat()}) is in the future "
            f"relative to IST ({cur.isoformat()})"
        )
    elif is_stale:
        status = "stale"
        warnings.append(
            f"Dataset is stale: newest observation is {age_days} days ({age_hours:.1f} h) old; "
            f"limit is {max_stale_days} days"
        )
    elif comp is None or comp < obs:
        status = "incomplete"
        warnings.append("Latest observation hour is missing valid PM2.5/PM10 measurements")
    else:
        status = "current"
        if age_hours > 24:
            warnings.append(f"Latest observation is {age_hours:.1f} hours ({age_days} days) old")

    return {
        "timezone": "Asia/Kolkata",
        "current_time_ist": cur.isoformat(),
        "current_date_ist": str(cur.date()),
        "latest_observation_ist": obs.isoformat(),
        "latest_complete_hour_ist": comp.isoformat() if comp is not None else None,
        "data_age_days": age_days,
        "data_age_hours": age_hours,
        "max_stale_days": int(max_stale_days),
        "freshness_status": status,
        "is_stale": bool(is_stale),
        "is_future": bool(is_future),
        "warnings": warnings,
    }


def forecast_target_from_input(
    latest_input: datetime | pd.Timestamp | str,
    horizon_days: int = 1,
    now: datetime | pd.Timestamp | str | None = None,
) -> dict:
    """Calculate forecast target date/timestamp from the actual latest valid input timestamp."""
    if horizon_days < 1:
        raise ValueError("horizon_days must be >= 1")
    cur = now_ist(now)
    inp = to_ist_aware(latest_input)
    if pd.isna(inp):
        raise ValueError("Latest input timestamp is missing")
    if inp > (cur + pd.Timedelta(hours=1)):
        raise ValueError(
            f"Refusing forecast: latest input timestamp {inp.isoformat()} is in the future "
            f"(IST now: {cur.isoformat()})"
        )
    inp_day = inp.normalize()
    target_ts = inp_day + pd.Timedelta(days=horizon_days)
    return {
        "latest_input_ist": inp.isoformat(),
        "based_on_data_through": str(inp_day.date()),
        "forecast_for": str(target_ts.date()),
        "forecast_target_ist": target_ts.isoformat(),
        "horizon_days": int(horizon_days),
        "horizon_hours": int(horizon_days * 24),
        "forecast_horizon": f"next_day (+{horizon_days}d / {horizon_days * 24}h daily CPCB AQI)",
    }
