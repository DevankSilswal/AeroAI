"""Loaders for CPCB station data.

Supported inputs
  * CPCB CCR "Data Repository" exports (csv / xlsx), local IST timestamps, hourly or 15-min.
  * Consolidated 15-minute parquet files (e.g. the Vonter/india-cpcb-aqi releases). Their
    `Timestamp` column is tagged "UTC" but the values are CPCB's local (IST) wall-clock times:
    the consolidation only attaches the label without shifting anything. Verified on the data
    itself (solar radiation peaks at 12:00 in the labels), so the tag is dropped, NOT converted.
    `validate.validate_hourly` re-checks this on every run.

Everything is returned as an hourly frame indexed by tz-naive local (IST) timestamps with canonical
column names. Sub-hourly data is averaged to hourly only when >= `min_fraction` of the expected
readings in that hour are present (CPCB-style 75 % rule). Wind direction is averaged as a
vector (WD_sin / WD_cos), never as a raw angle.
"""

from __future__ import annotations

import csv
import math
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


def parse_timestamps(values) -> pd.Series:
    """Parse mixed CPCB timestamp strings without swapping day and month.

    ISO strings (2026-03-04 ...) are year-first and parsed as such; everything else is read
    day-first (CCR exports: 04-03-2026 00:15 = 4 March). A blanket dayfirst=True would turn the
    ISO string 2026-03-04 into 3 April.
    """
    s = pd.Series(values).astype(str).str.strip()
    is_iso = s.str.match(r"^\d{4}-\d{1,2}-\d{1,2}")
    iso = pd.to_datetime(s.where(is_iso), format="ISO8601", errors="coerce")
    rest = pd.to_datetime(s.where(~is_iso), dayfirst=True, errors="coerce")
    out = iso.fillna(rest)
    return out.dt.tz_localize(None) if out.dt.tz is not None else out


def _canonical_frame(df: pd.DataFrame, ts: pd.Series) -> pd.DataFrame:
    """Pick recognised columns, coerce to numeric, wind direction -> sin/cos components."""
    out = pd.DataFrame(index=pd.DatetimeIndex(ts))
    for col in df.columns:
        canon = _REVERSE.get(_norm(col))
        if canon and canon not in out.columns:
            vals = df[col].replace(_NULLS, np.nan)
            out[canon] = pd.to_numeric(vals, errors="coerce").to_numpy()
    out = out[out.index.notna()]
    out = out.dropna(axis=1, how="all")  # e.g. sensors the station does not have (NH3, RF)
    if "WD" in out:
        rad = np.deg2rad(out["WD"])
        out["WD_sin"], out["WD_cos"] = np.sin(rad), np.cos(rad)
        out = out.drop(columns="WD")
    if not any(c in out.columns for c in ("PM2.5", "PM10")):
        raise ValueError(f"neither PM2.5 nor PM10 recognised; columns={list(df.columns)}")
    out.index.name = "timestamp"
    return out.sort_index()


def to_hourly(df: pd.DataFrame, min_fraction: float = 0.75) -> pd.DataFrame:
    """Average sub-hourly data to hourly. Hourly-or-coarser input is returned unchanged."""
    if len(df) < 3:
        return df
    step_min = df.index.to_series().diff().median() / pd.Timedelta(minutes=1)
    if not step_min or step_min >= 50:
        return df
    need = max(1, math.ceil(min_fraction * 60 / step_min))
    g = df.resample("h")
    return g.mean().where(g.count() >= need).dropna(how="all")


def _read_raw(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path, header=None, dtype=str)
    # Preamble lines can be narrower than the data, so pandas would infer the wrong column
    # count and drop rows. Read with csv.reader and pad every row to the widest one.
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
        rows = list(csv.reader(f))
    width = max((len(r) for r in rows), default=0)
    return pd.DataFrame([r + [""] * (width - len(r)) for r in rows], dtype=str)


def load_cpcb_file(path: str | Path, min_fraction: float = 0.75) -> pd.DataFrame:
    """CCR csv/xlsx export -> hourly frame (timestamps assumed local IST)."""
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
    ts = parse_timestamps(df[ts_col])
    try:
        return to_hourly(_canonical_frame(df, ts), min_fraction)
    except ValueError as e:
        raise ValueError(f"{path.name}: {e}") from e


def load_cpcb_parquet(path: str | Path, min_fraction: float = 0.75) -> pd.DataFrame:
    """Single-station 15-minute parquet (see module docstring on its timestamps) -> hourly."""
    path = Path(path)
    raw = pd.read_parquet(path)
    if "Station ID" in raw and raw["Station ID"].nunique() > 1:
        raise ValueError(f"{path.name}: contains several stations; filter to one first")
    ts = pd.to_datetime(raw["Timestamp"])
    if ts.dt.tz is not None:
        ts = ts.dt.tz_localize(None)  # keep the wall-clock values; the tag is wrong
    try:
        return to_hourly(_canonical_frame(raw, ts), min_fraction)
    except ValueError as e:
        raise ValueError(f"{path.name}: {e}") from e


def load_cpcb_dir(directory: str | Path, min_fraction: float = 0.75) -> pd.DataFrame:
    """Load all supported CPCB files recursively, across every year/month folder.

    This deliberately uses rglob: station exports are often organised as
    data/raw/cpcb/<year>/<month>/Raw_Data_*site_5594*15M.csv. Files are loaded
    in deterministic path order. For overlapping timestamps, each column keeps
    the last non-null reading, so a partial later export cannot erase a valid
    value from an earlier export.
    """
    directory = Path(directory)
    if not directory.exists() or not directory.is_dir():
        raise FileNotFoundError(f"CPCB data directory does not exist: {directory}")

    supported = {".csv", ".xlsx", ".xls", ".parquet"}
    files = sorted(
        (
            p
            for p in directory.rglob("*")
            if p.is_file()
            and p.suffix.lower() in supported
            and not p.name.startswith(".~")
            and not p.name.startswith(".")
        ),
        key=lambda p: p.as_posix().lower(),
    )
    if not files:
        raise FileNotFoundError(
            f"No csv/xlsx/xls/parquet files found recursively under {directory}"
        )

    frames: list[pd.DataFrame] = []
    failures: list[str] = []
    for file in files:
        try:
            frame = (
                load_cpcb_parquet(file, min_fraction)
                if file.suffix.lower() == ".parquet"
                else load_cpcb_file(file, min_fraction)
            )
            if not frame.empty:
                frames.append(frame)
        except Exception as exc:
            failures.append(f"{file}: {type(exc).__name__}: {exc}")

    if failures:
        details = "\n  - ".join(failures)
        raise ValueError(
            f"Failed to parse {len(failures)} CPCB file(s); refusing a partial dataset:\n  - "
            + details
        )
    if not frames:
        raise ValueError(f"No usable CPCB observations found under {directory}")

    combined = pd.concat(frames, axis=0, sort=False).sort_index(kind="stable")
    # groupby.last() is per-column last-non-null, unlike drop_duplicates(keep='last'),
    # which can discard earlier pollutant measurements when the final row is sparse.
    combined = combined.groupby(level=0, sort=True).last()
    combined.index = pd.DatetimeIndex(combined.index, name="timestamp")
    return combined.sort_index()
