"""Generate SYNTHETIC hourly data in a CPCB-like csv layout.

For pipeline smoke tests only. Numbers produced from this data are NOT results and must never
be reported. Replace with real CPCB exports in data/raw/cpcb/.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("out_dir", nargs="?", default="data/raw/cpcb")
ap.add_argument("--end", default="2025-12-31", help="last day (YYYY-MM-DD); 5 years are generated")
args = ap.parse_args()
out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(0)
end = pd.Timestamp(args.end).normalize() + pd.Timedelta(hours=23)
idx = pd.date_range(end - pd.DateOffset(years=5) + pd.Timedelta(hours=1), end, freq="h")
n = len(idx)
doy = np.asarray(idx.day_of_year)

season = 70 + 55 * np.cos(2 * np.pi * (doy - 15) / 365.25)  # winter peak
monsoon = (idx.month >= 7) & (idx.month <= 9)
season = np.where(monsoon, season * 0.55, season)  # monsoon wash-out
ar = np.zeros(n)
for i in range(1, n):
    ar[i] = 0.985 * ar[i - 1] + rng.normal(0, 0.06)
daily_cycle = 1 + 0.15 * np.sin(2 * np.pi * np.asarray(idx.hour) / 24)
pm25 = np.asarray(np.clip(season * np.exp(ar) * daily_cycle, 5, 900))
for d in ["2021-11-04", "2022-10-24", "2023-11-12", "2024-11-01", "2025-10-20", "2026-11-08"]:
    m = (idx >= pd.Timestamp(d)) & (idx < pd.Timestamp(d) + pd.Timedelta(days=2))
    pm25[m] *= 2.2

df = pd.DataFrame(
    {
        "From Date": idx.strftime("%d-%m-%Y %H:%M"),
        "PM2.5 (ug/m3)": pm25,
        "PM10 (ug/m3)": pm25 * 1.8 + rng.normal(0, 8, n),
        "NO2 (ug/m3)": 25 + 0.15 * pm25 + rng.normal(0, 5, n),
        "SO2 (ug/m3)": 8 + rng.normal(0, 2, n),
        "CO (mg/m3)": np.clip(0.6 + 0.004 * pm25 + rng.normal(0, 0.1, n), 0.05, None),
        "Ozone (ug/m3)": 30
        + 25 * np.clip(np.sin(2 * np.pi * (np.asarray(idx.hour) - 8) / 24), 0, None)
        + rng.normal(0, 5, n),
        "Temp (degree C)": 22
        + 10 * np.sin(2 * np.pi * (doy - 110) / 365.25)
        + rng.normal(0, 1.5, n),
        "RH (%)": np.clip(
            60 + 20 * np.sin(2 * np.pi * (doy - 200) / 365.25) + rng.normal(0, 8, n), 5, 100
        ),
    }
)
df = df.round(2)
mask = rng.random(n) < 0.04
df.loc[mask, df.columns[1:]] = np.nan
df.loc[(idx > "2023-03-01") & (idx < "2023-03-10"), df.columns[1:]] = np.nan  # a data gap
text = df.astype(object).where(df.notna(), "None")
preamble = "Station: SYNTHETIC TEST STATION\nSource: generated\n\n"
(out_dir / "synthetic_station.csv").write_text(preamble + text.to_csv(index=False))
print(f"wrote {out_dir / 'synthetic_station.csv'} ({n} rows)")
