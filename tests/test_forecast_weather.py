import pandas as pd

import aeroai.ingest.weather as W
from aeroai.aqi import daily_aqi
from aeroai.features import build_features, daily_weather


def _fc_hourly(days=45, start="2024-01-01"):
    idx = pd.date_range(start, periods=24 * days, freq="h")
    return pd.DataFrame(
        {
            "temperature_2m": 10.0,
            "relative_humidity_2m": 50.0,
            "precipitation": 0.0,
            "wind_speed_10m": 2.0,
            "cloud_cover": 10.0,
            "surface_pressure": 900.0,
        },
        index=idx,
    )


def test_row_t_gets_the_forecast_for_day_t_plus_1(hourly):
    daily = daily_aqi(hourly)
    fc = _fc_hourly()
    fc.loc["2024-01-11", "precipitation"] = 2.0  # rain forecast FOR 11 January
    X, _ = build_features(daily, [1], [3], [], forecast_daily=daily_weather(fc, prefix="fc_"))
    assert X.loc["2024-01-10", "fc_precipitation"] == 48.0
    assert X.loc["2024-01-10", "fc_rain_day"] == 1.0
    assert X.loc["2024-01-11", "fc_rain_day"] == 0.0  # the forecast for the 12th is dry


def test_forecast_features_do_not_leak_later_days(hourly):
    daily = daily_aqi(hourly)
    fc = _fc_hourly()
    X, _ = build_features(daily, [1], [3], [], forecast_daily=daily_weather(fc, prefix="fc_"))
    fc2 = fc.copy()
    fc2.loc["2024-01-12":, "precipitation"] = 9.0  # changes forecasts for day >= t+2
    X2, _ = build_features(daily, [1], [3], [], forecast_daily=daily_weather(fc2, prefix="fc_"))
    pd.testing.assert_series_equal(X.loc["2024-01-10"], X2.loc["2024-01-10"], check_names=False)


def test_missing_forecast_for_the_last_day_gives_nan_not_an_error(hourly):
    daily = daily_aqi(hourly)
    fc = _fc_hourly(days=20)  # forecasts stop before the data does
    X, _ = build_features(daily, [1], [3], [], forecast_daily=daily_weather(fc, prefix="fc_"))
    assert X["fc_temperature_2m"].iloc[-1] != X["fc_temperature_2m"].iloc[-1]  # NaN


class _Resp:
    def __init__(self, payload):
        self._p = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._p


def test_previous_day1_requests_the_lead_time_variables(monkeypatch):
    calls = []

    def fake_get(url, params=None, timeout=0):
        calls.append((url, params))
        idx = pd.date_range(params["start_date"], periods=48, freq="h")
        hourly = {"time": [t.strftime("%Y-%m-%dT%H:%M") for t in idx]}
        for v in params["hourly"].split(","):
            hourly[v] = list(range(48))
        return _Resp({"hourly": hourly})

    monkeypatch.setattr(W.requests, "get", fake_get)
    df = W.fetch_previous_day1(30.3, 78.0, "2024-01-01", "2024-01-02")
    assert len(calls) == 1 and "previous-runs-api" in calls[0][0]
    assert all(v.endswith("_previous_day1") for v in calls[0][1]["hourly"].split(","))
    assert list(df.columns) == W.FORECAST_VARS  # suffix stripped
    assert df.index.name == "timestamp"
