"""Historical hourly weather from the Open-Meteo archive API (ERA5-based reanalysis)."""

from __future__ import annotations

import time

import pandas as pd
import requests

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "surface_pressure",
    "cloud_cover",
]


def fetch_weather(lat: float, lon: float, start: str, end: str, retries: int = 4) -> pd.DataFrame:
    """Fetch hourly weather for [start, end] (YYYY-MM-DD), in yearly chunks."""
    frames = []
    for year_start in pd.date_range(start, end, freq="YS-JAN").union([pd.Timestamp(start)]):
        chunk_start = max(pd.Timestamp(start), year_start)
        chunk_end = min(pd.Timestamp(end), pd.Timestamp(year=chunk_start.year, month=12, day=31))
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": chunk_start.strftime("%Y-%m-%d"),
            "end_date": chunk_end.strftime("%Y-%m-%d"),
            "hourly": ",".join(HOURLY_VARS),
            "timezone": "Asia/Kolkata",
        }
        for attempt in range(retries):
            try:
                r = requests.get(ARCHIVE_URL, params=params, timeout=60)
                r.raise_for_status()
                break
            except requests.RequestException:
                if attempt == retries - 1:
                    raise
                time.sleep(2**attempt)
        hourly = r.json()["hourly"]
        df = pd.DataFrame(hourly)
        df["time"] = pd.to_datetime(df["time"])
        frames.append(df.set_index("time"))
    out = pd.concat(frames)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out.index.name = "timestamp"
    return out


PREV_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
FORECAST_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "cloud_cover",
    "surface_pressure",
]


def _get_json(url: str, params: dict, retries: int = 4) -> dict:
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=60)
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("unreachable")


def _hourly_frame(payload: dict, strip: str = "") -> pd.DataFrame:
    df = pd.DataFrame(payload["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    df = df.set_index("time")
    if strip:
        df.columns = [c.removesuffix(strip) for c in df.columns]
    df.index.name = "timestamp"
    return df


def fetch_previous_day1(lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    """Hourly forecasts issued ~24 h ahead (Open-Meteo Previous Runs API, available from 2024-01).

    Unlike the Historical Forecast API (stitched from the first hours of every model run, i.e.
    almost analysis quality) this is a true day-ahead forecast, so using it as a feature does
    not leak the future.
    """
    suffix = "_previous_day1"
    frames = []
    for year_start in pd.date_range(start, end, freq="YS-JAN").union([pd.Timestamp(start)]):
        a = max(pd.Timestamp(start), year_start)
        b = min(pd.Timestamp(end), pd.Timestamp(year=a.year, month=12, day=31))
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": a.strftime("%Y-%m-%d"),
            "end_date": b.strftime("%Y-%m-%d"),
            "hourly": ",".join(v + suffix for v in FORECAST_VARS),
            "timezone": "Asia/Kolkata",
        }
        frames.append(_hourly_frame(_get_json(PREV_RUNS_URL, params), strip=suffix))
    out = pd.concat(frames)
    return out[~out.index.duplicated(keep="last")].sort_index()


def fetch_tomorrow_forecast(lat: float, lon: float) -> pd.DataFrame:
    """Live hourly forecast (yesterday .. +2 days) from the regular Open-Meteo forecast API."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(FORECAST_VARS),
        "past_days": 1,
        "forecast_days": 3,
        "timezone": "Asia/Kolkata",
    }
    return _hourly_frame(_get_json(FORECAST_URL, params, retries=2))
