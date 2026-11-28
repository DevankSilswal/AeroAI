import numpy as np
import pandas as pd

from aeroai.aqi import daily_aqi
from aeroai.features import build_features


def _xy(hourly):
    daily = daily_aqi(hourly)
    return daily, *build_features(daily, [1, 2, 7], [3, 7], ["2024-02-01"])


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
    pd.testing.assert_series_equal(X.loc[t].drop("AQI_change_1d"),
                                   X2.loc[t].drop("AQI_change_1d"), check_names=False)


def test_event_features(hourly):
    _, X, _ = _xy(hourly)
    # target day for row 2024-01-31 is 2024-02-01 (Diwali in this fake config)
    assert X.loc["2024-01-31", "diwali_window"] == 1
    assert X.loc["2024-01-10", "diwali_window"] == 0
