import numpy as np
import pandas as pd

from aeroai.clean import clean_hourly


def _cfg(flatline=None, saturation=None):
    return {
        "quality": {
            "cleaning": {
                "enabled": True,
                "flatline_columns": flatline or {},
                "saturation_caps": saturation or {},
            }
        }
    }


def test_flatline_run_is_removed():
    idx = pd.date_range("2024-01-01", periods=100, freq="h")
    s = pd.Series(np.random.default_rng(0).normal(900, 2, 100), index=idx)
    s.iloc[10:40] = 800.0  # 30-hour stuck run
    df = pd.DataFrame({"BP": s})
    cleaned, report = clean_hourly(df, _cfg(flatline={"BP": 24}))
    assert cleaned["BP"].iloc[10:40].isna().all()
    assert not cleaned["BP"].iloc[:10].isna().any()
    assert report["flatline"]["BP"]["hours_removed"] == 30
    assert report["flatline"]["BP"]["longest_run_hours"] == 30


def test_flatline_below_threshold_is_kept():
    idx = pd.date_range("2024-01-01", periods=50, freq="h")
    s = pd.Series(np.random.default_rng(1).normal(900, 2, 50), index=idx)
    s.iloc[5:15] = 800.0  # only 10 hours, below the 24h threshold
    df = pd.DataFrame({"BP": s})
    cleaned, report = clean_hourly(df, _cfg(flatline={"BP": 24}))
    assert not cleaned["BP"].isna().any()
    assert report["flatline"] == {}


def test_saturation_is_removed():
    idx = pd.date_range("2024-01-01", periods=10, freq="h")
    s = pd.Series([300.0, 500.0, 1000.0, 1000.0, 400.0] * 2, index=idx)
    df = pd.DataFrame({"PM10": s})
    cleaned, report = clean_hourly(df, _cfg(saturation={"PM10": 1000.0}))
    remaining = cleaned["PM10"].dropna()
    assert (remaining < 1000.0).all()
    assert report["saturation"]["PM10"]["hours_removed"] == 4


def test_untouched_columns_pass_through_unchanged():
    idx = pd.date_range("2024-01-01", periods=30, freq="h")
    df = pd.DataFrame({"BP": 800.0, "PM2.5": np.arange(30, dtype=float)}, index=idx)
    cleaned, _ = clean_hourly(df, _cfg(flatline={"BP": 1000}))  # threshold never met
    pd.testing.assert_series_equal(cleaned["PM2.5"], df["PM2.5"])


def test_nan_runs_are_not_counted_as_flatline():
    idx = pd.date_range("2024-01-01", periods=50, freq="h")
    s = pd.Series(np.random.default_rng(2).normal(900, 2, 50), index=idx)
    s.iloc[10:40] = np.nan
    df = pd.DataFrame({"BP": s})
    cleaned, report = clean_hourly(df, _cfg(flatline={"BP": 24}))
    assert report["flatline"] == {}
    assert cleaned["BP"].iloc[10:40].isna().all()  # still NaN, just not newly flagged
