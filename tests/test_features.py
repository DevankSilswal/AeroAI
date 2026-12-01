import numpy as np
import pandas as pd

from aeroai.aqi import daily_aqi, hourly_derived_aqi
from aeroai.features import build_features


def _xy(hourly, with_hourly=False):
    daily = daily_aqi(hourly)
    ha = hourly_derived_aqi(hourly) if with_hourly else None
    return daily, *build_features(
        daily,
        [1, 2, 7],
        [3, 7],
        ["2024-02-01"],
        hourly=hourly if with_hourly else None,
        hourly_aqi=ha,
    )


def test_target_is_next_day(hourly):
    daily, X, y = _xy(hourly)
    d = pd.Timestamp("2024-01-10")
    assert y.loc[d] == daily.loc[d + pd.Timedelta(days=1), "AQI"]
    assert np.isnan(y.iloc[-1])


def test_no_future_leakage(hourly):
    """Changing day t+1 or later must not change features at day t."""
    daily, X, _ = _xy(hourly)
    d2 = daily.copy()
    d2.loc["2024-01-12":, ["AQI", "PM2.5", "PM10"]] *= 3
    X2, _ = build_features(d2, [1, 2, 7], [3, 7], ["2024-02-01"])
    t = pd.Timestamp("2024-01-11")
    pd.testing.assert_series_equal(
        X.loc[t].drop("AQI_change_1d"), X2.loc[t].drop("AQI_change_1d"), check_names=False
    )


def test_event_features(hourly):
    _, X, _ = _xy(hourly)
    # target day for row 2024-01-31 is 2024-02-01 (Diwali in this fake config)
    assert X.loc["2024-01-31", "diwali_window"] == 1
    assert X.loc["2024-01-10", "diwali_window"] == 0


def test_hourly_features_do_not_leak_future_hours(hourly):
    daily, X1, _ = _xy(hourly, with_hourly=True)
    assert {"PM2.5_last_3h", "PM2.5_last_6h", "hourly_aqi_last"} <= set(X1.columns)

    h2 = hourly.copy()
    d2 = daily.copy()
    cutoff = pd.Timestamp("2024-01-12 00:00")
    h2.loc[cutoff:, ["PM2.5", "PM10", "NO2", "CO", "Ozone"]] *= 4
    d2 = daily_aqi(h2)
    ha2 = hourly_derived_aqi(h2)
    X2, _ = build_features(d2, [1, 2, 7], [3, 7], ["2024-02-01"], hourly=h2, hourly_aqi=ha2)
    t = pd.Timestamp("2024-01-11")
    pd.testing.assert_series_equal(X1.loc[t], X2.loc[t], check_names=False)


def test_missing_hours_stay_nan_in_hourly_features(hourly):
    h = hourly.copy()
    h.loc["2024-01-10 18:00":"2024-01-10 23:00", "PM2.5"] = np.nan
    _, X, _ = _xy(h, with_hourly=True)
    assert np.isnan(X.loc["2024-01-10", "PM2.5_last_6h"])
    assert np.isnan(X.loc["2024-01-10", "PM2.5_last_3h"])
