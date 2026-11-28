"""Parser for CPCB CCR (Central Control Room) station exports (csv / xlsx).

CPCB export layouts vary (preamble rows, unit suffixes in headers, different date formats),
so the parser is deliberately tolerant: it locates the header row, normalises column names
and maps them to canonical names. If a real export fails to parse, adjust ALIASES / TS_NAMES
rather than hard-coding a layout.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np
import pandas as pd

TS_NAMES = {"fromdate", "timestamp", "datetime", "date", "fromdatetime", "from"}

ALIASES: dict[str, list[str]] = {
    "PM2.5": ["pm2.5", "pm25", "pm2_5"],
    "PM10": ["pm10"],
    "NO2": ["no2"],
    "SO2": ["so2"],
    "CO": ["co"],
    "Ozone": ["ozone", "o3"],
    "NH3": ["nh3"],
    "AT": ["at", "temp", "temperature", "ambienttemperature", "airtemp"],
    "RH": ["rh", "relativehumidity", "humidity"],
    "WS": ["ws", "windspeed"],
    "WD": ["wd", "winddirection"],
    "BP": ["bp", "barometricpressure", "pressure"],
    "RF": ["rf", "rainfall", "rain"],
    "SR": ["sr", "solarradiation"],
}
_REVERSE = {alias: canon for canon, names in ALIASES.items() for alias in names}
_NULLS = ["None", "none", "NA", "N/A", "NaN", "nan", "-", "--", "---", "", "Null", "null"]


def _norm(col: object) -> str:
    s = re.sub(r"\(.*?\)", "", str(col))  # drop "(ug/m3)" style unit suffixes
    return re.sub(r"[^a-z0-9.]", "", s.lower().strip())


def _read_raw(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path, header=None, dtype=str)
    # Preamble lines can be narrower than the data, so pandas would infer the wrong column
    # count and drop rows. Read with csv.reader and pad every row to the widest one.
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
        rows = list(csv.reader(f))
    width = max((len(r) for r in rows), default=0)
    return pd.DataFrame([r + [""] * (width - len(r)) for r in rows], dtype=str)


def load_cpcb_file(path: str | Path) -> pd.DataFrame:
    """Return an hourly frame indexed by timestamp with canonical column names."""
    path = Path(path)
    raw = _read_raw(path)

    header_row = None
    for i in range(min(len(raw), 40)):
        if any(_norm(v) in TS_NAMES for v in raw.iloc[i].tolist()):
            header_row = i
            break
    if header_row is None:
        raise ValueError(f"{path.name}: no timestamp column found in first 40 rows")

    df = raw.iloc[header_row + 1 :].copy()
    df.columns = [str(c).strip() for c in raw.iloc[header_row].tolist()]

    ts_col = next(c for c in df.columns if _norm(c) in TS_NAMES)
    ts = pd.to_datetime(df[ts_col], dayfirst=True, errors="coerce")

    out = pd.DataFrame(index=ts)
    for col in df.columns:
        canon = _REVERSE.get(_norm(col))
        if canon and canon not in out.columns:
            vals = df[col].replace(_NULLS, np.nan)
            out[canon] = pd.to_numeric(vals, errors="coerce").to_numpy()
    out = out[out.index.notna()]
    if not any(c in out.columns for c in ("PM2.5", "PM10")):
        raise ValueError(
            f"{path.name}: neither PM2.5 nor PM10 recognised; columns={list(df.columns)}"
        )
    out.index.name = "timestamp"
    return out.sort_index()


def load_cpcb_dir(directory: str | Path) -> pd.DataFrame:
    """Load and merge every csv/xlsx in a directory (overlaps resolved: last file wins)."""
    directory = Path(directory)
    files = sorted([*directory.glob("*.csv"), *directory.glob("*.xlsx"), *directory.glob("*.xls")])
    if not files:
        raise FileNotFoundError(f"No csv/xlsx files in {directory}")
    frames = [load_cpcb_file(f) for f in files]
    merged = pd.concat(frames)
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    return merged
