
import os
import glob
import re
import hashlib
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error
from aeroai.aqi import sub_index

# Load hourly pollutant data
hourly = pd.read_parquet("data/processed/hourly.parquet")
hourly.index = pd.to_datetime(hourly.index)
hourly = hourly.sort_index()

hourly = hourly.reindex(pd.date_range(
    hourly.index.min().floor("h"),
    hourly.index.max().ceil("h"),
    freq="h"
))

# Load CPCB Excel AQI observations
files = sorted(glob.glob(os.path.expanduser(
    "~/Downloads/AQI_Data_Station_Level_Site_5594*Hourly*.xlsx"
)))

seen = set()
records = []

for f in files:
    with open(f, "rb") as fp:
        digest = hashlib.md5(fp.read()).hexdigest()

    if digest in seen:
        continue
    seen.add(digest)

    match = re.search(
        r"_([A-Za-z]+)_(20\d{2})_Hourly",
        os.path.basename(f)
    )
    if not match:
        continue

    month, year = match.groups()
    month_num = pd.to_datetime(month, format="%B").month
    df = pd.read_excel(f, sheet_name=0)

    for _, row in df.iterrows():
        try:
            date = pd.Timestamp(
                int(year), month_num, int(row.iloc[0])
            )
        except (ValueError, TypeError):
            continue

        for col in df.columns[1:25]:
            try:
                hour = pd.to_datetime(str(col)).hour
                value = pd.to_numeric(row[col], errors="coerce")
            except (ValueError, TypeError):
                continue

            if pd.notna(value):
                records.append((
                    date + pd.Timedelta(hours=hour),
                    float(value)
                ))

cpcb = pd.DataFrame(
    records, columns=["timestamp", "CPCB_AQI"]
)
cpcb = cpcb.drop_duplicates("timestamp")
cpcb = cpcb.set_index("timestamp").sort_index()

# Recalculate rolling concentrations and subindices
pollutants_24h = ["PM2.5", "PM10", "NO2", "SO2", "NH3"]
pollutants_8h = ["CO", "Ozone"]

rolling = {}
sub = {}

for p in pollutants_24h:
    if p in hourly:
        rolling[p] = hourly[p].rolling(
            24, min_periods=16
        ).mean()
        sub[p] = sub_index(rolling[p], p)

for p in pollutants_8h:
    if p in hourly:
        rolling[p] = hourly[p].rolling(
            8, min_periods=6
        ).mean()
        sub[p] = sub_index(rolling[p], p)

rolling = pd.DataFrame(rolling)
sub = pd.DataFrame(sub)

valid_count = sub.notna().sum(axis=1)
has_pm = sub[["PM2.5", "PM10"]].notna().any(axis=1)

calculated = sub.max(axis=1).where(
    (valid_count >= 3) & has_pm
)

# Inspect five largest mismatch cases
targets = [
    "2025-02-12 22:00",
    "2025-02-12 21:00",
    "2022-10-25 03:00",
    "2024-06-12 16:00",
    "2023-07-07 14:00",
]

for target in targets:
    t = pd.Timestamp(target)

    print("\n" + "=" * 75)
    print("PROBLEM TIMESTAMP:", t)

    for ts in pd.date_range(
        t - pd.Timedelta(hours=2),
        t + pd.Timedelta(hours=2),
        freq="h"
    ):
        if ts not in hourly.index:
            continue

        c = cpcb["CPCB_AQI"].get(ts, np.nan)
        a = calculated.get(ts, np.nan)

        print(f"\n{ts} | CPCB={c} | CALCULATED={a}")

        print("Hourly concentrations:")
        print(hourly.loc[ts].to_dict())

        print("Rolling concentrations:")
        print(rolling.loc[ts].round(2).to_dict())

        print("Subindices:")
        print(sub.loc[ts].to_dict())

print("\nAUDIT COMPLETE — no project files modified.")

