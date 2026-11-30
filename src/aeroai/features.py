"""Daily feature engineering.

Forecast timing: the model runs at the end of day t and predicts AQI of day t+1.
Every feature therefore uses information from day <= t only (rolling windows are inclusive of t,
lags are positive). Calendar/event features describe the *target* day t+1, which is known in
advance. The target is AQI(t+1).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BASE_COLS = [
    "PM2.5",
    "PM10",
    "NO2",
    "SO2",
    "CO",
    "Ozone",
    "AT",
    "RH",
    "WS",
    "BP",
    "SR",
    "WD_sin",
    "WD_cos",
]
WEATHER_AGG = {
    "temperature_2m": "mean",
    "relative_humidity_2m": "mean",
    "precipitation": "sum",
    "wind_speed_10m": "mean",
    "surface_pressure": "mean",
    "cloud_cover": "mean",
}


def daily_weather(weather_hourly: pd.DataFrame, prefix: str = "wx_") -> pd.DataFrame:
    """Daily aggregates of hourly weather. prefix 'wx_' = observed/reanalysis (day t),
    'fc_' = day-ahead forecast (indexed by the day it is a forecast FOR)."""
    cols = {c: a for c, a in WEATHER_AGG.items() if c in weather_hourly}
    out = weather_hourly.resample("D").agg(cols)
    out.columns = [f"{prefix}{c}" for c in out.columns]
    return out


def _event_features(target_dates: pd.DatetimeIndex, diwali_dates: list[str]) -> pd.DataFrame:
    diwali = pd.to_datetime(diwali_dates)
    if len(diwali):
        delta = np.array(
            [(d - diwali).days[np.abs((d - diwali).days).argmin()] for d in target_dates]
        )
    else:
        delta = np.full(len(target_dates), 99)
    md = target_dates.month * 100 + target_dates.day
    return pd.DataFrame(
        {
            "days_to_diwali": np.clip(delta, -10, 10),
            "diwali_window": (np.abs(delta) <= 2).astype(int),
            "stubble_season": ((md >= 1015) & (md <= 1130)).astype(int),
            "winter": np.isin(target_dates.month, [12, 1, 2]).astype(int),
        },
        index=target_dates,
    )


def build_features(
    daily: pd.DataFrame,
    lags: list[int],
    roll_windows: list[int],
    diwali_dates: list[str],
    weather_daily: pd.DataFrame | None = None,
    forecast_daily: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y) indexed by day t. y is AQI(t+1) and NaN for the latest day."""
    d = daily.copy()
    d = d.reindex(pd.date_range(d.index.min(), d.index.max(), freq="D"))
    if weather_daily is not None:
        d = d.join(weather_daily, how="left")

    cols = [c for c in BASE_COLS if c in d] + ["AQI"]
    X = pd.DataFrame(index=d.index)
    for c in cols:
        X[c] = d[c]
    X["AQI_change_1d"] = d["AQI"].diff(1)

    for lag in lags:
        for c in ("AQI", "PM2.5", "PM10"):
            if c in d:
                X[f"{c}_lag{lag}"] = d[c].shift(lag)
    for w in roll_windows:
        X[f"AQI_mean{w}"] = d["AQI"].rolling(w, min_periods=max(2, w // 2)).mean()
        X[f"AQI_std{w}"] = d["AQI"].rolling(w, min_periods=max(2, w // 2)).std()
        if "PM2.5" in d:
            X[f"PM2.5_mean{w}"] = d["PM2.5"].rolling(w, min_periods=max(2, w // 2)).mean()

    for c in [c for c in d.columns if c.startswith("wx_")]:
        X[c] = d[c]

    target_dates = d.index + pd.Timedelta(days=1)
    if forecast_daily is not None:
        # row t receives the day-ahead forecast for day t+1 (known at the end of day t)
        fc = forecast_daily.reindex(target_dates)
        fc.index = d.index
        for c in fc.columns:
            X[c] = fc[c]
        if "fc_precipitation" in X:
            wet = (X["fc_precipitation"] > 1.0).astype(float)
            X["fc_rain_day"] = wet.where(X["fc_precipitation"].notna())
    doy = target_dates.day_of_year.to_numpy()
    X["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    X["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    X["dow"] = target_dates.day_of_week.to_numpy()
    ev = _event_features(target_dates, diwali_dates)
    for c in ev.columns:
        X[c] = ev[c].to_numpy()

    y = d["AQI"].shift(-1)
    y.name = "target_AQI_next_day"
    return X, y
