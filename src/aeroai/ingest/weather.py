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
