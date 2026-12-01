"""Daily + hourly-derived feature engineering for next-day AQI forecasting.

Forecast timing: the model runs after hour 23:00 of day t and predicts the
CPCB-method daily AQI of day t+1. Every feature therefore uses information from
timestamps <= day t 23:00 only (daily rolling windows are inclusive of t, lags
are positive, and intraday hourly features use only hours 00:00..23:00 of day t).
Calendar/event features describe the *target* day t+1, which is known in advance.
The target is AQI(t+1).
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


def hourly_intraday_features(
    hourly: pd.DataFrame,
    hourly_aqi: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Aggregate causal intraday hourly signals per calendar day (hours 00:00..23:00 of day t).

    Strictly avoids future leakage: row `t` only reads hourly timestamps whose calendar
    date equals `t` (00:00..23:00 IST). Missing hours remain NaN (never fabricated).
    """
    if hourly.empty:
        return pd.DataFrame()
    h = hourly.sort_index()
    dates = h.index.normalize()
    hrs = h.index.hour
    idx = pd.date_range(dates.min(), dates.max(), freq="D")
    out = pd.DataFrame(index=idx)

    for p in ("PM2.5", "PM10"):
        if p in h.columns:
            late3 = h.loc[hrs >= 21, p].groupby(dates[hrs >= 21]).mean()
            late6 = h.loc[hrs >= 18, p].groupby(dates[hrs >= 18]).mean()
            daytime = (
                h.loc[(hrs >= 10) & (hrs <= 16), p].groupby(dates[(hrs >= 10) & (hrs <= 16)]).mean()
            )
            out[f"{p}_last_3h"] = late3.reindex(idx)
            out[f"{p}_last_6h"] = late6.reindex(idx)
            out[f"{p}_daytime_mean"] = daytime.reindex(idx)
            out[f"{p}_evening_delta"] = out[f"{p}_last_6h"] - out[f"{p}_daytime_mean"]
            out[f"{p}_hourly_std"] = h[p].groupby(dates).std().reindex(idx)
            out[f"{p}_valid_hours"] = h[p].groupby(dates).count().reindex(idx).fillna(0.0)

    for p in ("Ozone", "NO2", "CO"):
        if p in h.columns:
            out[f"{p}_last_6h"] = h.loc[hrs >= 18, p].groupby(dates[hrs >= 18]).mean().reindex(idx)
            out[f"{p}_hourly_max"] = h[p].groupby(dates).max().reindex(idx)

    if (
        hourly_aqi is not None
        and not hourly_aqi.empty
        and "hourly_derived_aqi" in hourly_aqi.columns
    ):
        ha = hourly_aqi["hourly_derived_aqi"].sort_index()
        ha_dates = ha.index.normalize()
        out["hourly_aqi_last"] = ha.groupby(ha_dates).last().reindex(idx)
        out["hourly_aqi_max"] = ha.groupby(ha_dates).max().reindex(idx)

    return out


def build_features(
    daily: pd.DataFrame,
    lags: list[int],
    roll_windows: list[int],
    diwali_dates: list[str],
    weather_daily: pd.DataFrame | None = None,
    forecast_daily: pd.DataFrame | None = None,
    hourly: pd.DataFrame | None = None,
    hourly_aqi: pd.DataFrame | None = None,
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

    if hourly is not None and not hourly.empty:
        hf = hourly_intraday_features(hourly, hourly_aqi=hourly_aqi).reindex(d.index)
        for c in hf.columns:
            X[c] = hf[c]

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
    X["is_weekend"] = (target_dates.day_of_week >= 5).astype(int)
    ev = _event_features(target_dates, diwali_dates)
    for c in ev.columns:
        X[c] = ev[c].to_numpy()

    y = d["AQI"].shift(-1)
    y.name = "target_AQI_next_day"
    return X, y
