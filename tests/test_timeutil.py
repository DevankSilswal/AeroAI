import pandas as pd
import pytest

from aeroai.timeutil import (
    IST,
    assess_freshness,
    forecast_target_from_input,
    latest_complete_hour,
    now_ist,
)
from aeroai.validate import DataQualityError, validate_hourly


def test_now_ist_uses_asia_kolkata_and_handles_utc_midnight_rollover():
    # 2026-11-30 19:00 UTC is 2026-12-01 00:30 IST
    cur = now_ist("2026-11-30T19:00:00Z")
    assert str(cur.tzinfo) == str(IST)
    assert str(cur.date()) == "2026-12-01"
    assert cur.hour == 0 and cur.minute == 30


def test_forecast_target_handles_month_year_and_leap_boundaries():
    # Month boundary: Nov 30 -> Dec 1
    r1 = forecast_target_from_input("2026-11-30 23:00:00", now="2026-12-01T10:00:00+05:30")
    assert r1["based_on_data_through"] == "2026-11-30"
    assert r1["forecast_for"] == "2026-12-01"

    # Year boundary: Dec 31 -> Jan 1
    r2 = forecast_target_from_input("2025-12-31 23:00:00", now="2026-01-01T08:00:00+05:30")
    assert r2["forecast_for"] == "2026-01-01"

    # Leap year 2024: Feb 28 -> Feb 29 -> Mar 1
    r3 = forecast_target_from_input("2024-02-28 23:00:00", now="2024-03-01T08:00:00+05:30")
    assert r3["forecast_for"] == "2024-02-29"
    r4 = forecast_target_from_input("2024-02-29 23:00:00", now="2024-03-01T08:00:00+05:30")
    assert r4["forecast_for"] == "2024-03-01"

    # Non-leap year 2025: Feb 28 -> Mar 1
    r5 = forecast_target_from_input("2025-02-28 23:00:00", now="2025-03-01T08:00:00+05:30")
    assert r5["forecast_for"] == "2025-03-01"


def test_forecast_target_rejects_future_observation():
    with pytest.raises(ValueError, match="future"):
        forecast_target_from_input("2026-12-05 10:00:00", now="2026-12-01T10:00:00+05:30")


def test_assess_freshness_distinguishes_current_incomplete_stale_and_future():
    now = "2026-12-01T10:00:00+05:30"

    cur = assess_freshness("2026-12-01 09:00:00", "2026-12-01 09:00:00", now=now, max_stale_days=3)
    assert cur["freshness_status"] == "current"
    assert cur["is_stale"] is False

    inc = assess_freshness("2026-12-01 09:00:00", "2026-12-01 07:00:00", now=now, max_stale_days=3)
    assert inc["freshness_status"] == "incomplete"

    stale = assess_freshness(
        "2026-11-25 23:00:00", "2026-11-25 23:00:00", now=now, max_stale_days=3
    )
    assert stale["freshness_status"] == "stale"
    assert stale["is_stale"] is True
    assert stale["data_age_days"] == 6

    fut = assess_freshness("2026-12-02 00:00:00", "2026-12-02 00:00:00", now=now, max_stale_days=3)
    assert fut["freshness_status"] == "future_invalid"
    assert fut["is_future"] is True


def test_latest_complete_hour_ignores_trailing_nan_pm_rows():
    idx = pd.date_range("2026-11-28 20:00", periods=4, freq="h")
    df = pd.DataFrame(
        {"PM2.5": [40.0, 42.0, None, None], "PM10": [60.0, 62.0, None, None]}, index=idx
    )
    assert latest_complete_hour(df) == pd.Timestamp("2026-11-28 21:00")


def test_validate_hourly_rejects_future_timestamps():
    idx = pd.date_range("2026-12-02 00:00", periods=10, freq="h")
    df = pd.DataFrame({"PM2.5": 50.0, "PM10": 80.0}, index=idx)
    with pytest.raises(DataQualityError, match="future"):
        validate_hourly(df, now="2026-12-01T10:00:00+05:30")
