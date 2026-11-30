"""CPCB National AQI calculation (vectorised).

Units: CO in mg/m3, everything else in ug/m3.
Daily AQI rules implemented:
  * 24h pollutants (PM2.5, PM10, NO2, SO2, NH3): daily mean, needs >= min_hours_24h valid hours.
  * 8h pollutants (CO, Ozone): max rolling 8h mean of the day, needs >= min_hours_8h valid hours.
  * AQI = max sub-index; needs >= min_pollutants sub-indices and at least one of PM2.5/PM10.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

AQI_EDGES = [0, 50, 100, 200, 300, 400, 500]

CONC_EDGES: dict[str, list[float]] = {
    "PM2.5": [0, 30, 60, 90, 120, 250, 500],
    "PM10": [0, 50, 100, 250, 350, 430, 600],
    "NO2": [0, 40, 80, 180, 280, 400, 1000],
    "SO2": [0, 40, 80, 380, 800, 1600, 2000],
    "Ozone": [0, 50, 100, 168, 208, 748, 1000],
    "CO": [0, 1, 2, 10, 17, 34, 50],
    "NH3": [0, 200, 400, 800, 1200, 1800, 2400],
}

POLLUTANTS_24H = ["PM2.5", "PM10", "NO2", "SO2", "NH3"]
POLLUTANTS_8H = ["CO", "Ozone"]
PM = ["PM2.5", "PM10"]
MET = ["AT", "RH", "WS", "BP", "SR", "WD_sin", "WD_cos"]

CATEGORY_BINS = [-np.inf, 50, 100, 200, 300, 400, np.inf]
CATEGORY_LABELS = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]


def sub_index(values: pd.Series, pollutant: str) -> pd.Series:
    """Piecewise-linear CPCB sub-index. Negative/NaN -> NaN, above top edge -> 500."""
    if pollutant not in CONC_EDGES:
        raise ValueError(f"Unsupported pollutant: {pollutant}")
    x = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    out = np.interp(x, CONC_EDGES[pollutant], AQI_EDGES)
    out[np.isnan(x) | (x < 0)] = np.nan
    return pd.Series(np.rint(out), index=values.index)


def aqi_category(aqi: pd.Series) -> pd.Series:
    return pd.cut(aqi, bins=CATEGORY_BINS, labels=CATEGORY_LABELS)


def daily_aqi(
    hourly: pd.DataFrame,
    min_hours_24h: int = 16,
    min_hours_8h: int = 6,
    min_pollutants: int = 3,
) -> pd.DataFrame:
    """Daily pollutant values, sub-indices and AQI from an hourly frame (DatetimeIndex)."""
    h = hourly.sort_index()
    h = h.reindex(pd.date_range(h.index.min().floor("h"), h.index.max().ceil("h"), freq="h"))

    daily: dict[str, pd.Series] = {}
    for p in POLLUTANTS_24H:
        if p in h:
            g = h[p].resample("D")
            daily[p] = g.mean().where(g.count() >= min_hours_24h)
    for p in POLLUTANTS_8H:
        if p in h:
            roll = h[p].rolling(8, min_periods=min_hours_8h).mean()
            daily[p] = roll.resample("D").max()

    out = pd.DataFrame(daily)
    sub = pd.DataFrame({f"{p}_AQI": sub_index(out[p], p) for p in out.columns})
    n_valid = sub.notna().sum(axis=1)
    has_pm = sub[[f"{p}_AQI" for p in PM if f"{p}_AQI" in sub]].notna().any(axis=1)

    aqi = sub.max(axis=1, skipna=True).where((n_valid >= min_pollutants) & has_pm)
    # idxmax raises on all-NaN rows (e.g. a day with no data), so only evaluate valid rows
    dominant = pd.Series(np.nan, index=sub.index, dtype=object)
    any_valid = sub.notna().any(axis=1)
    dominant[any_valid] = sub[any_valid].idxmax(axis=1).str.replace("_AQI", "", regex=False)
    dominant = dominant.where(aqi.notna())

    out = pd.concat([out, sub], axis=1)
    for m in MET:  # station weather: daily mean, needs >= 12 valid hours
        if m in h:
            g = h[m].resample("D")
            out[m] = g.mean().where(g.count() >= 12)
    out["AQI"] = aqi
    out["AQI_category"] = aqi_category(aqi)
    out["dominant"] = dominant
    out["n_subindices"] = n_valid
    return out
