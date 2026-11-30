import numpy as np
import pandas as pd
import pytest

from aeroai.ingest.cpcb import (
    _canonical_frame,
    load_cpcb_dir,
    load_cpcb_file,
    load_cpcb_parquet,
    to_hourly,
)


def _raw_15min(n_readings=192, station="site_1"):
    ts = pd.date_range("2024-01-01 00:00", periods=n_readings, freq="15min", tz="UTC")
    return ts, pd.DataFrame(
        {
            "Station ID": station,
            "Timestamp": ts,
            "PM2.5 (µg/m³)": 10.0,
            "PM10 (µg/m³)": 20.0,
            "NH3 (µg/m³)": np.nan,  # sensor the station does not have
            "WD (deg)": 350.0,
        }
    )


def test_timestamps_keep_wall_clock_time(tmp_path):
    """The parquet's 'UTC' tag is wrong (values are local IST); the loader must NOT shift them."""
    ts, df = _raw_15min()
    df.loc[ts >= pd.Timestamp("2024-01-01 18:30", tz="UTC"), "PM2.5 (µg/m³)"] = 100.0
    df.to_parquet(tmp_path / "s.parquet")
    h = load_cpcb_parquet(tmp_path / "s.parquet")
    assert h.index.tz is None
    assert h.index.min() == pd.Timestamp("2024-01-01 00:00")
    assert h.loc["2024-01-01 18:00", "PM2.5"] == pytest.approx((10 + 10 + 100 + 100) / 4)
    assert h.loc["2024-01-01 19:00", "PM2.5"] == 100.0
    assert "NH3" not in h.columns  # all-NaN sensors dropped
    assert "WD" not in h.columns and {"WD_sin", "WD_cos"} <= set(h.columns)


def test_75_percent_rule():
    idx = pd.date_range("2024-01-01 00:00", periods=8, freq="15min")
    df = pd.DataFrame({"PM2.5": np.arange(8, dtype=float)}, index=idx)
    df = df.drop(df.index[[3, 4, 5]])  # hour 0 keeps 3/4 readings, hour 1 keeps 2/4
    h = to_hourly(df)
    assert h.loc["2024-01-01 00:00", "PM2.5"] == pytest.approx(1.0)  # 3 of 4 -> kept
    assert pd.Timestamp("2024-01-01 01:00") not in h.index  # 2 of 4 -> dropped


def test_hourly_input_is_untouched():
    idx = pd.date_range("2024-01-01", periods=10, freq="h")
    df = pd.DataFrame({"PM2.5": np.arange(10, dtype=float)}, index=idx)
    pd.testing.assert_frame_equal(to_hourly(df), df)


def test_wind_direction_is_averaged_as_a_vector():
    ts = pd.Series(pd.date_range("2024-01-01", periods=4, freq="15min"))
    raw = pd.DataFrame({"PM2.5": [1, 1, 1, 1], "WD (deg)": [350, 10, 350, 10]})
    h = to_hourly(_canonical_frame(raw, ts))
    angle = np.degrees(np.arctan2(h["WD_sin"].iloc[0], h["WD_cos"].iloc[0]))
    assert abs(angle) < 1.0  # a naive mean of the angles would give 180


def test_several_stations_rejected(tmp_path):
    _, a = _raw_15min(8, "s1")
    _, b = _raw_15min(8, "s2")
    pd.concat([a, b]).to_parquet(tmp_path / "m.parquet")
    with pytest.raises(ValueError, match="several stations"):
        load_cpcb_parquet(tmp_path / "m.parquet")


def test_load_dir_mixes_parquet_and_overlaps(tmp_path):
    ts, df = _raw_15min()
    df.to_parquet(tmp_path / "a.parquet")
    assert not load_cpcb_dir(tmp_path).index.duplicated().any()


def test_csv_with_iso_timestamps_keeps_month_and_day(tmp_path):
    rows = ["Timestamp,PM2.5 (\u00b5g/m\u00b3),PM10 (\u00b5g/m\u00b3)"]
    for i, t in enumerate(pd.date_range("2026-03-04 00:00", periods=8, freq="15min")):
        rows.append(f"{t:%Y-%m-%d %H:%M:%S},{10 + i},{20 + i}")
    (tmp_path / "raw.csv").write_text("\n".join(rows), encoding="utf-8")
    h = load_cpcb_file(tmp_path / "raw.csv")
    assert h.index.min() == pd.Timestamp("2026-03-04 00:00")  # 4 March, not 3 April
    assert h.loc["2026-03-04 00:00", "PM2.5"] == pytest.approx(11.5)


def test_csv_with_day_first_timestamps_is_read_day_first(tmp_path):
    """CCR-style dd-mm-yyyy stays day-first: 04-03-2026 is 4 March."""
    rows = ["From Date,PM2.5 (ug/m3),PM10 (ug/m3)"]
    for i, t in enumerate(pd.date_range("2026-03-04 00:00", periods=8, freq="15min")):
        rows.append(f"{t:%d-%m-%Y %H:%M},{10 + i},{20 + i}")
    (tmp_path / "ccr.csv").write_text("\n".join(rows), encoding="utf-8")
    assert load_cpcb_file(tmp_path / "ccr.csv").index.min() == pd.Timestamp("2026-03-04 00:00")
