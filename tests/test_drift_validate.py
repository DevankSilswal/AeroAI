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
