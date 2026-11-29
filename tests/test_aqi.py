import numpy as np
import pandas as pd

from aeroai.aqi import daily_aqi, sub_index


def test_subindex_breakpoints():
    s = pd.Series([0, 30, 60, 90, 120, 250, 999, -1, np.nan])
    out = sub_index(s, "PM2.5")
    assert out.iloc[:6].tolist() == [0, 50, 100, 200, 300, 400]
    assert out.iloc[6] == 500
    assert out.iloc[7:].isna().all()


def test_subindex_interpolates():
    assert sub_index(pd.Series([45.0]), "PM2.5").iloc[0] == 75


def test_daily_requires_hours_and_pm(hourly):
    d = daily_aqi(hourly)
    assert d["AQI"].notna().all()
    # knock out PM for one day -> AQI must be NaN (PM is mandatory)
    h = hourly.copy()
    h.loc["2024-01-05", ["PM2.5", "PM10"]] = np.nan
    assert np.isnan(daily_aqi(h).loc["2024-01-05", "AQI"])


def test_daily_min_16_hours(hourly):
    h = hourly.copy()
    h.loc["2024-01-06 00:00":"2024-01-06 10:00", "PM2.5"] = np.nan  # 11 missing -> 13 valid
    d = daily_aqi(h)
    assert np.isnan(d.loc["2024-01-06", "PM2.5"])
    assert not np.isnan(d.loc["2024-01-06", "PM10"])


def test_dominant_pollutant(hourly):
    d = daily_aqi(hourly)
    assert set(d["dominant"].dropna()) <= {"PM2.5", "PM10", "NO2", "SO2", "CO", "Ozone"}


def test_full_day_gap_does_not_crash(hourly):
    h = hourly.copy()
    h.loc["2024-01-08"] = np.nan
    d = daily_aqi(h)
    assert np.isnan(d.loc["2024-01-08", "AQI"])
    assert pd.isna(d.loc["2024-01-08", "dominant"])
    assert d.loc["2024-01-07", "AQI"] > 0


def test_station_weather_is_passed_through(hourly):
    h = hourly.copy()
    h["AT"] = 20.0
    h["WS"] = 1.5
    d = daily_aqi(h)
    assert (d["AT"].dropna() == 20.0).all() and (d["WS"].dropna() == 1.5).all()
