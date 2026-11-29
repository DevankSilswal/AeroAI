import numpy as np
import pandas as pd
import pytest

from aeroai.monitoring.drift import psi
from aeroai.validate import DataQualityError, validate_hourly


def test_psi_identical_is_near_zero():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(0, 1, 2000))
    b = pd.Series(rng.normal(0, 1, 2000))
    assert psi(a, b) < 0.05


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(0, 1, 2000))
    b = pd.Series(rng.normal(2, 1, 500))
    assert psi(a, b) > 0.25


def test_validate_ok(hourly):
    assert validate_hourly(hourly)["ok"]


def test_validate_rejects_duplicates(hourly):
    bad = pd.concat([hourly, hourly.iloc[:5]])
    with pytest.raises(DataQualityError):
        validate_hourly(bad)


def test_validate_rejects_missing_pm(hourly):
    with pytest.raises(DataQualityError):
        validate_hourly(hourly.drop(columns=["PM2.5", "PM10"]))


def _hourly_with_sr(peak_hour):
    idx = pd.date_range("2024-01-01", periods=24 * 60, freq="h")
    rng = np.random.default_rng(0)
    sr = 400 * np.exp(-0.5 * ((idx.hour - peak_hour) / 3.0) ** 2) + rng.normal(0, 1, len(idx))
    sr = np.clip(sr, 0, None)               # radiation cannot be negative
    return pd.DataFrame({"PM2.5": 50.0, "SR": sr}, index=idx)


def test_validate_accepts_local_noon_solar_peak():
    assert validate_hourly(_hourly_with_sr(12))["solar_peak_hour"] == 12


def test_validate_rejects_shifted_clock():
    with pytest.raises(DataQualityError, match="shifted"):
        validate_hourly(_hourly_with_sr(7))    # what a 5.5 h mis-conversion would produce
