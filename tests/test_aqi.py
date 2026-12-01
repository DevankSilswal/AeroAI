import numpy as np
import pandas as pd

from aeroai.aqi import daily_aqi, hourly_derived_aqi, sub_index


def test_subindex_breakpoints():
    s = pd.Series([0, 30, 60, 90, 120, 250, 999, -1, np.nan])
    out = sub_index(s, "PM2.5")
    assert out.iloc[:6].tolist() == [0, 50, 100, 200, 300, 400]
    assert out.iloc[6] == 500
    assert out.iloc[7:].isna().all()


def test_all_seven_cpcb_pollutants_and_boundary_values():
    expected_midpoints = {
        "PM2.5": (45.0, 75),
        "PM10": (175.0, 150),
        "NO2": (40.0, 50),
        "SO2": (80.0, 100),
        "NH3": (200.0, 50),
        "CO": (1.5, 75),
        "Ozone": (100.0, 100),
    }
    for pol, (val, expected) in expected_midpoints.items():
        s = pd.Series([0.0, val, -0.1, 1e6])
        res = sub_index(s, pol)
        assert res.iloc[0] == 0
        assert res.iloc[1] == expected
        assert np.isnan(res.iloc[2])
        assert res.iloc[3] == 500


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
    # Missing day must not inherit previous day's 8-hour CO or Ozone rolling window
    assert np.isnan(d.loc["2024-01-08", "CO"])
    assert np.isnan(d.loc["2024-01-08", "Ozone"])
    assert d.loc["2024-01-07", "AQI"] > 0


def test_hourly_derived_aqi_is_causal_and_labelled_non_official(hourly):
    est = hourly_derived_aqi(hourly)
    assert "hourly_derived_aqi" in est.columns
    assert (est["is_official_cpcb_aqi"] == False).all()  # noqa: E712
    assert est["hourly_derived_aqi"].notna().any()

    # Mutating future hours must not affect earlier hourly derived AQI estimates
    h2 = hourly.copy()
    t = pd.Timestamp("2024-01-15 12:00")
    h2.loc[t + pd.Timedelta(hours=1) :, ["PM2.5", "PM10", "Ozone"]] *= 5
    est2 = hourly_derived_aqi(h2)
    pd.testing.assert_series_equal(
        est.loc[:t, "hourly_derived_aqi"], est2.loc[:t, "hourly_derived_aqi"]
    )


def test_station_weather_is_passed_through(hourly):
    h = hourly.copy()
    h["AT"] = 20.0
    h["WS"] = 1.5
    d = daily_aqi(h)
    assert (d["AT"].dropna() == 20.0).all() and (d["WS"].dropna() == 1.5).all()
