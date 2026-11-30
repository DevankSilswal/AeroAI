"""Download one station's 15-minute CPCB data from the Vonter/india-cpcb-aqi yearly releases.

The yearly parquet files cover all of India (hundreds of MB each). Each year is streamed to a
temporary directory, filtered to the requested station, and deleted again, so only a few MB
are kept. Source data: CPCB Data Repository (airquality.cpcb.gov.in), consolidated by Vonter,
ODbL licence - keep attribution when sharing derived data.

    python scripts/fetch_cpcb_station.py --station site_5594 --years 2022 2023 2024 2025
"""

import argparse
import tempfile
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import requests

URL = "https://github.com/Vonter/india-cpcb-aqi/releases/download/{y}/cpcb-air-quality-{y}.parquet"
ID_COLS = ["Station ID", "State", "City", "Station Name"]


def fetch_year(year: int, station: str, tmp: Path) -> pd.DataFrame:
    dest = tmp / f"{year}.parquet"
    with requests.get(URL.format(y=year), stream=True, timeout=120) as r:
        r.raise_for_status()
        expected = int(r.headers.get("content-length", 0))
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    if expected and dest.stat().st_size != expected:
        got = dest.stat().st_size
        raise RuntimeError(f"{year}: truncated download ({got} of {expected} bytes)")
    df = pq.read_table(dest, filters=[("Station ID", "=", station)]).to_pandas()
    dest.unlink()
    print(f"{year}: {len(df)} rows")
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--station", default="site_5594")  # Doon University, Dehradun - UKPCB
    ap.add_argument("--years", type=int, nargs="+", default=[2022, 2023, 2024, 2025])
    ap.add_argument("--out", default="data/raw/cpcb")
    a = ap.parse_args()

    with tempfile.TemporaryDirectory() as t:
        frames = [fetch_year(y, a.station, Path(t)) for y in a.years]
    df = pd.concat(frames, ignore_index=True)
    if df.empty:
        raise SystemExit(f"No rows for station {a.station}")
    keep = (
        ID_COLS
        + ["Timestamp"]
        + [
            c
            for c in df.columns
            if c not in ID_COLS + ["Timestamp"]
            and pd.to_numeric(df[c], errors="coerce").notna().any()
        ]
    )
    df = df[keep].sort_values("Timestamp").drop_duplicates("Timestamp")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{a.station}_15min_{min(a.years)}-{max(a.years)}.parquet"
    df.to_parquet(path, index=False)
    print(f"wrote {path}: {len(df)} rows, {df['Timestamp'].min()} -> {df['Timestamp'].max()} (UTC)")


if __name__ == "__main__":
    main()
