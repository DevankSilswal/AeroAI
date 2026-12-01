from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv

from aeroai.config import load_config, resolve
from aeroai.forecast import resolve_optional
from aeroai.timeutil import assess_freshness, latest_complete_hour, now_ist

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

API_URL = os.getenv("AEROAI_API_URL", "http://127.0.0.1:8000").rstrip("/")
API_KEY = os.getenv("AEROAI_API_KEY", "")
PROMETHEUS_URL = os.getenv("AEROAI_PROMETHEUS_URL", "http://127.0.0.1:9090").rstrip("/")
GRAFANA_URL = os.getenv("AEROAI_GRAFANA_URL", "http://127.0.0.1:3000").rstrip("/")

POLLUTANT_UNITS = {
    "PM2.5": "µg/m³",
    "PM10": "µg/m³",
    "NO2": "µg/m³",
    "SO2": "µg/m³",
    "NH3": "µg/m³",
    "Ozone": "µg/m³",
    "CO": "mg/m³",
}

st.set_page_config(
    page_title="AeroAI | Air Quality Monitoring & Forecasting",
    page_icon="🌿",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1450px;
    }
    [data-testid="stMetric"] {
        background: var(--secondary-background-color);
        padding: 15px;
        border-radius: 10px;
        border: 1px solid rgba(128, 128, 128, 0.15);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def read_json(path: Path) -> dict:
    try:
        with path.open(encoding="utf-8") as file:
            result = json.load(file)
            return result if isinstance(result, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


@st.cache_data(ttl=120)
def load_parquet_frame(path_str: str) -> pd.DataFrame:
    path = Path(path_str)
    if not path.exists():
        return pd.DataFrame()
    data = pd.read_parquet(path)
    data.index = pd.to_datetime(data.index, errors="coerce")
    data = data.loc[~data.index.isna()].sort_index()
    return data


def api_get(endpoint: str) -> tuple[dict | None, str | None]:
    headers = {}
    if API_KEY:
        headers["X-API-Key"] = API_KEY
    try:
        response = requests.get(f"{API_URL}/{endpoint}", headers=headers, timeout=5)
        if response.status_code >= 400:
            detail = None
            try:
                detail = response.json().get("detail")
            except ValueError:
                detail = response.text
            return None, f"HTTP {response.status_code}: {detail or response.reason}"
        return response.json(), None
    except (requests.RequestException, ValueError) as exc:
        return None, str(exc)


def fetch_text(url: str) -> tuple[str | None, str | None]:
    try:
        r = requests.get(url, timeout=3)
        r.raise_for_status()
        return r.text, None
    except requests.RequestException as exc:
        return None, str(exc)


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        match = re.match(
            r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", line
        )
        if match:
            name, val = match.groups()
            try:
                metrics[name] = metrics.get(name, 0.0) + float(val)
            except ValueError:
                continue
    return metrics


def read_local_mlflow_runs(db_path: Path, limit: int = 10) -> list[dict]:
    if not db_path.exists():
        return []
    try:
        conn = sqlite3.connect(str(db_path))
        rows = conn.execute(
            """
            SELECT r.run_uuid, e.name, r.name, r.status, r.start_time
            FROM runs r
            JOIN experiments e ON r.experiment_id = e.experiment_id
            WHERE r.lifecycle_stage = 'active'
            ORDER BY r.start_time DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        out = []
        for run_uuid, exp_name, run_name, status, start_ms in rows:
            metrics_rows = conn.execute(
                "SELECT key, value FROM metrics WHERE run_uuid = ?", (run_uuid,)
            ).fetchall()
            m = {k: v for k, v in metrics_rows}
            ts = pd.to_datetime(start_ms, unit="ms", utc=True).tz_convert("Asia/Kolkata")
            out.append(
                {
                    "Run ID": run_uuid[:12],
                    "Experiment": exp_name,
                    "Run Name": run_name or "",
                    "Status": status,
                    "Started (IST)": ts.strftime("%Y-%m-%d %H:%M IST"),
                    "XGB RMSE": m.get("xgboost_rmse"),
                    "Skill": m.get("promotion_skill"),
                    "Promoted": bool(m.get("promotion_gate_passed", 0)),
                }
            )
        conn.close()
        return out
    except sqlite3.Error:
        return []


def number(value, digits=1) -> str:
    try:
        if value is None or pd.isna(value):
            return "N/A"
        return f"{float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return "N/A"


def category_for_aqi(value) -> str:
    if pd.isna(value):
        return "Unavailable"
    if value <= 50:
        return "Good"
    if value <= 100:
        return "Satisfactory"
    if value <= 200:
        return "Moderate"
    if value <= 300:
        return "Poor"
    if value <= 400:
        return "Very Poor"
    return "Severe"


def health_message(category: str) -> str:
    messages = {
        "Good": "Air quality is good. Enjoy normal outdoor activities.",
        "Satisfactory": "Minor breathing discomfort may occur in sensitive people.",
        "Moderate": "People with lung or heart conditions should take care.",
        "Poor": "Reduce prolonged outdoor activity, especially if sensitive.",
        "Very Poor": "Avoid prolonged outdoor exposure where possible.",
        "Severe": "Avoid outdoor physical activity and follow health advice.",
    }
    return messages.get(category, "AQI information is not available.")


def safe_metric(value) -> bool:
    return isinstance(value, (int, float)) and pd.notna(value)


try:
    cfg = load_config()
except (OSError, ValueError) as exc:
    st.error(f"Could not load configuration: {exc}")
    st.stop()

mon_dir = resolve(cfg, "monitoring_dir")
model_dir = resolve(cfg, "model_dir")
daily_path = resolve(cfg, "daily")
hourly_raw_path = resolve(cfg, "hourly")
hourly_clean_path = resolve_optional(cfg, "hourly_clean", "data/processed/hourly_clean.parquet")
hourly_aqi_path = resolve_optional(cfg, "hourly_aqi", "data/processed/hourly_aqi.parquet")

cleaning_enabled = bool(cfg.get("quality", {}).get("cleaning", {}).get("enabled", False))
active_hourly_path = (
    hourly_clean_path if cleaning_enabled and hourly_clean_path.exists() else hourly_raw_path
)

daily_df = load_parquet_frame(str(daily_path))
hourly_df = load_parquet_frame(str(active_hourly_path))
hourly_aqi_df = load_parquet_frame(str(hourly_aqi_path))

ingest_report = read_json(mon_dir / "ingest_report.json")
quality_report = read_json(mon_dir / "quality_report.json")
cleaning_report = read_json(mon_dir / "cleaning_report.json")
training_report = read_json(mon_dir / "training_report.json")
drift_report = read_json(mon_dir / "drift_report.json")
promotion_result = read_json(mon_dir / "promotion_result.json")
pipeline_status = read_json(mon_dir / "pipeline_status.json")
refresh_report = read_json(mon_dir / "refresh_report.json")
source_manifest = read_json(mon_dir / "source_manifest.json")
metadata = read_json(model_dir / "metadata.json")
model_file = model_dir / "model.json"

max_stale_days = int(cfg.get("quality", {}).get("max_stale_days", 3))
current_ist = now_ist()

st.title("🌿 AeroAI — Air Quality Monitoring & Forecasting")
station_cfg = cfg.get("station", {})
st.caption(
    f"Station: {station_cfg.get('name', 'Doon University, Dehradun (site_5594)')} | "
    f"Current IST: {current_ist.strftime('%Y-%m-%d %H:%M:%S %Z')}"
)

with st.sidebar:
    st.title("AeroAI")
    st.caption("CPCB Hourly Pipeline · Next-Day Daily AQI Forecast")
    st.divider()
    if st.button("Refresh dashboard", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    st.divider()
    st.caption("System Time (IST)")
    st.write(current_ist.strftime("%Y-%m-%d %H:%M %Z"))
    st.caption("Station")
    lat = station_cfg.get("lat", 30.2694)
    lon = station_cfg.get("lon", 78.0442)
    st.write(f"`{station_cfg.get('id', 'site_5594')}` ({lat}, {lon})")
    st.caption("Model Target")
    st.write("Next-day CPCB-method daily AQI (model estimate, not an official CPCB forecast).")

if daily_df.empty and hourly_df.empty:
    st.error("No processed hourly or daily datasets found. Run the AeroAI data pipeline first.")
    st.stop()

if not hourly_df.empty:
    latest_obs_ts = pd.Timestamp(hourly_df.index.max())
    comp_hour = latest_complete_hour(hourly_df)
elif not daily_df.empty:
    latest_obs_ts = pd.Timestamp(daily_df.index.max())
    comp_hour = latest_obs_ts
else:
    latest_obs_ts = None
    comp_hour = None

freshness = assess_freshness(
    latest_observation=latest_obs_ts,
    latest_complete=comp_hour,
    now=current_ist,
    max_stale_days=max_stale_days,
)

valid_daily_aqi = daily_df["AQI"].dropna() if "AQI" in daily_df.columns else pd.Series(dtype=float)
latest_daily_date = pd.Timestamp(valid_daily_aqi.index.max()) if not valid_daily_aqi.empty else None
latest_daily_aqi = float(valid_daily_aqi.iloc[-1]) if not valid_daily_aqi.empty else None
latest_daily_cat = (
    category_for_aqi(latest_daily_aqi) if latest_daily_aqi is not None else "Unavailable"
)

valid_hourly_est = (
    hourly_aqi_df["hourly_derived_aqi"].dropna()
    if not hourly_aqi_df.empty and "hourly_derived_aqi" in hourly_aqi_df.columns
    else pd.Series(dtype=float)
)
latest_hourly_est_ts = (
    pd.Timestamp(valid_hourly_est.index.max()) if not valid_hourly_est.empty else None
)
latest_hourly_est_val = float(valid_hourly_est.iloc[-1]) if not valid_hourly_est.empty else None

health, health_error = api_get("health")
ready, ready_error = api_get("ready")

forecast, forecast_error = None, None
if API_KEY or os.getenv("AEROAI_ENV") == "dev":
    forecast, forecast_error = api_get("forecast")
else:
    forecast_error = "AEROAI_API_KEY is not configured in .env (or set AEROAI_ENV=dev locally)."

overview_tab, history_tab, forecast_tab, performance_tab, quality_tab, services_tab = st.tabs(
    [
        "Overview",
        "Historical AQI",
        "Forecast",
        "Model Performance",
        "Data Quality & Pipeline",
        "API & Monitoring",
    ]
)

# A. OVERVIEW
with overview_tab:
    st.subheader("Clock & Data Freshness (IST)")
    c_clk1, c_clk2, c_clk3, c_clk4 = st.columns(4)
    c_clk1.metric("Current Date/Time (IST)", current_ist.strftime("%Y-%m-%d %H:%M"))
    c_clk2.metric(
        "Latest CPCB Observation",
        latest_obs_ts.strftime("%Y-%m-%d %H:%M IST") if latest_obs_ts is not None else "N/A",
    )
    c_clk3.metric(
        "Latest Complete Hour",
        comp_hour.strftime("%Y-%m-%d %H:%M IST") if comp_hour is not None else "N/A",
    )
    age_label = (
        f"{freshness['data_age_days']}d ({freshness['data_age_hours']:.1f}h)"
        if freshness["data_age_days"] is not None
        else "N/A"
    )
    c_clk4.metric(
        "Data Freshness / Status", f"{freshness['freshness_status'].upper()} · {age_label}"
    )

    if freshness["is_future"]:
        st.error(freshness["warnings"][0])
    elif freshness["is_stale"]:
        st.warning(
            f"STALE DATA WARNING: Newest CPCB observation is from "
            f"{freshness['latest_observation_ist']} ({freshness['data_age_days']} days old; "
            f"limit is {max_stale_days} days). Do not treat old data as live readings."
        )
    elif freshness["freshness_status"] == "incomplete":
        st.warning("Latest observation hour is incomplete (missing valid PM2.5/PM10).")
    elif freshness["data_age_hours"] and freshness["data_age_hours"] > 24:
        latest_lbl = latest_obs_ts.strftime("%Y-%m-%d %H:%M IST")
        st.info(
            f"Note: CPCB data is within the {max_stale_days}-day freshness window but is "
            f"{freshness['data_age_hours']:.1f} hours old (latest: {latest_lbl})."
        )

    st.divider()
    st.subheader("Latest Observed AQI vs Model Forecast Estimate")

    o1, o2, o3, o4 = st.columns(4)
    obs_date_lbl = latest_daily_date.date() if latest_daily_date is not None else "N/A"
    o1.metric(
        f"Observed Daily AQI ({obs_date_lbl})",
        number(latest_daily_aqi),
        help="Official CPCB-method daily AQI computed from hourly readings.",
    )
    o2.metric("Observed Category", latest_daily_cat)
    o3.metric(
        "Forecast AQI Estimate",
        number(forecast.get("predicted_aqi")) if forecast else "Unavailable",
        help="Model-estimated next-day daily AQI, not an official CPCB forecast.",
    )
    o4.metric(
        "Forecast Target Date",
        forecast.get("forecast_for", "Unavailable") if forecast else "Unavailable",
    )

    if latest_hourly_est_val is not None and latest_hourly_est_ts is not None:
        est_ts_lbl = latest_hourly_est_ts.strftime("%Y-%m-%d %H:%M IST")
        st.caption(
            f"Latest hourly rolling AQI estimate ({est_ts_lbl}): "
            f"**{number(latest_hourly_est_val)}** ({category_for_aqi(latest_hourly_est_val)}) — "
            "24h/8h rolling indicator only, **not** an official CPCB published AQI."
        )

    if latest_daily_aqi is not None:
        st.info(
            f"Observed daily air quality advisory ({latest_daily_date.date()}): "
            f"{health_message(latest_daily_cat)}"
        )

    st.divider()
    col_m1, col_m2 = st.columns(2)
    with col_m1:
        st.markdown("**Active Champion Model**")
        st.write(
            f"- Model: `{metadata.get('model_name', 'xgboost')}` "
            f"(`{metadata.get('model_version', 'N/A')}`)\n"
            f"- Trained at: `{metadata.get('trained_at', 'N/A')}`\n"
            f"- Data through: `{metadata.get('data_end', 'N/A')}`"
        )
    with col_m2:
        st.markdown("**Data Quality Summary**")
        if quality_report:
            st.write(
                f"- Validation gate: `{'PASS' if quality_report.get('ok') else 'FAIL'}`\n"
                f"- Hourly rows: `{quality_report.get('rows', 'N/A'):,}` | "
                f"Missing hour slots: `{quality_report.get('missing_hour_slots', 'N/A'):,}`\n"
                f"- Solar peak hour: `{quality_report.get('solar_peak_hour', 'N/A')}:00 IST`"
            )
        else:
            st.write(
                "Quality report not yet generated (`data/monitoring/quality_report.json` missing)."
            )

    if not valid_daily_aqi.empty:
        st.divider()
        st.subheader("Recent Daily Observed AQI (Last 30 Calendar Days Available)")
        recent = daily_df[["AQI"]].tail(30)
        st.line_chart(recent, y="AQI", height=280)
        st.caption(
            "Observed CPCB-method daily AQI. Missing days are left blank (never interpolated)."
        )

# B. HISTORICAL AQI
with history_tab:
    st.subheader("Historical Air Quality Explorer")
    resolution = st.radio(
        "Data Resolution",
        options=["Daily (CPCB-method AQI)", "Hourly (Observations & Rolling AQI Estimate)"],
        horizontal=True,
    )

    if resolution.startswith("Daily"):
        if daily_df.empty or "AQI" not in daily_df.columns:
            st.warning("Daily dataset (`data/processed/daily.parquet`) is unavailable.")
        else:
            first_d = daily_df.index.min().date()
            last_d = daily_df.index.max().date()
            default_start = max(first_d, (pd.Timestamp(last_d) - pd.Timedelta(days=90)).date())
            c1, c2 = st.columns(2)
            start_d = c1.date_input(
                "From", value=default_start, min_value=first_d, max_value=last_d, key="daily_start"
            )
            end_d = c2.date_input(
                "To", value=last_d, min_value=first_d, max_value=last_d, key="daily_end"
            )

            if start_d > end_d:
                st.error("Start date cannot be after end date.")
            else:
                filtered = daily_df.loc[
                    (daily_df.index.date >= start_d) & (daily_df.index.date <= end_d)
                ]
                if filtered.empty:
                    st.warning("No records in selected range.")
                else:
                    s1, s2, s3, s4 = st.columns(4)
                    s1.metric(
                        "Valid AQI Days", f"{int(filtered['AQI'].notna().sum())} / {len(filtered)}"
                    )
                    s2.metric("Average Daily AQI", number(filtered["AQI"].mean()))
                    s3.metric("Max Daily AQI", number(filtered["AQI"].max()))
                    s4.metric("Min Daily AQI", number(filtered["AQI"].min()))

                    st.line_chart(filtered[["AQI"]], y="AQI", height=320)
                    st.caption(
                        "Daily CPCB-method AQI (gaps indicate days failing CPCB "
                        "minimum-hours/PM availability rules)."
                    )

                    pollutants = [
                        p
                        for p in ["PM2.5", "PM10", "NO2", "SO2", "CO", "Ozone"]
                        if p in filtered.columns
                    ]
                    if pollutants:
                        sel = st.selectbox("Select daily pollutant", pollutants, key="daily_poll")
                        unit = POLLUTANT_UNITS.get(sel, "")
                        st.line_chart(filtered[[sel]], y=sel, height=260)
                        st.caption(
                            f"Daily {sel} ({unit}) — gaps indicate missing/insufficient "
                            "hourly coverage."
                        )

                    disp_cols = [
                        c
                        for c in [
                            "AQI",
                            "AQI_category",
                            "dominant",
                            "PM2.5",
                            "PM10",
                            "NO2",
                            "SO2",
                            "CO",
                            "Ozone",
                        ]
                        if c in filtered.columns
                    ]
                    st.dataframe(
                        filtered[disp_cols].sort_index(ascending=False), use_container_width=True
                    )
    else:
        st.info(
            "Hourly resolution displays raw/cleaned hourly CPCB pollutant observations and an "
            "explicitly derived 24h/8h rolling hourly AQI estimate (`hourly_derived_aqi`). "
            "The rolling hourly AQI estimate is **not** an official CPCB published AQI."
        )
        if hourly_df.empty:
            st.warning("Hourly dataset (`hourly.parquet` / `hourly_clean.parquet`) is unavailable.")
        else:
            first_h = hourly_df.index.min().date()
            last_h = hourly_df.index.max().date()
            default_h_start = max(first_h, (pd.Timestamp(last_h) - pd.Timedelta(days=14)).date())
            h1, h2 = st.columns(2)
            start_h = h1.date_input(
                "From", value=default_h_start, min_value=first_h, max_value=last_h, key="hr_start"
            )
            end_h = h2.date_input(
                "To", value=last_h, min_value=first_h, max_value=last_h, key="hr_end"
            )

            if start_h > end_h:
                st.error("Start date cannot be after end date.")
            else:
                # Reindex to complete hourly grid so missing hours appear honestly as gaps
                grid = pd.date_range(
                    pd.Timestamp(start_h), pd.Timestamp(end_h) + pd.Timedelta(hours=23), freq="h"
                )
                hf = hourly_df.reindex(grid)
                if not hourly_aqi_df.empty and "hourly_derived_aqi" in hourly_aqi_df.columns:
                    hf = hf.join(hourly_aqi_df[["hourly_derived_aqi"]], how="left")

                m1, m2, m3 = st.columns(3)
                present_hrs = int(hf.dropna(how="all").shape[0])
                m1.metric("Observed Hours / Total Slots", f"{present_hrs:,} / {len(grid):,}")
                if "PM2.5" in hf.columns:
                    m2.metric("Mean Hourly PM2.5 (µg/m³)", number(hf["PM2.5"].mean()))
                if "hourly_derived_aqi" in hf.columns:
                    m3.metric(
                        "Mean Hourly Rolling AQI Est.", number(hf["hourly_derived_aqi"].mean())
                    )

                if "hourly_derived_aqi" in hf.columns and hf["hourly_derived_aqi"].notna().any():
                    st.subheader("Hourly Rolling AQI Estimate (Non-Official)")
                    st.line_chart(hf[["hourly_derived_aqi"]], y="hourly_derived_aqi", height=280)

                pollutants = [
                    p for p in ["PM2.5", "PM10", "NO2", "SO2", "CO", "Ozone"] if p in hf.columns
                ]
                if pollutants:
                    sel_h = st.selectbox("Select hourly pollutant", pollutants, key="hr_poll")
                    st.line_chart(hf[[sel_h]], y=sel_h, height=280)
                    st.caption(
                        f"Hourly {sel_h} ({POLLUTANT_UNITS.get(sel_h, '')}), Asia/Kolkata (IST). "
                        "Missing hours are uninterpolated."
                    )

# C. FORECAST
with forecast_tab:
    st.subheader("Next-Day Daily AQI Forecast")
    st.caption(
        "AeroAI produces a **next-day (+1 day / 24h) daily CPCB-method AQI forecast** "
        "from hourly CPCB observations. It does not output synthetic hourly steps."
    )

    if forecast and isinstance(forecast, dict):
        fc1, fc2, fc3, fc4 = st.columns(4)
        fc1.metric("Predicted Daily AQI", number(forecast.get("predicted_aqi")))
        fc2.metric("Predicted Category", forecast.get("category", "N/A"))
        fc3.metric("Forecast Target Date", forecast.get("forecast_for", "N/A"))
        fc4.metric("Latest Input Date", forecast.get("based_on_data_through", "N/A"))

        pred_type = forecast.get("prediction_type", "model_estimate")
        fc_model = forecast.get("model_name", "xgboost")
        fc_ver = forecast.get("model_version", "N/A")
        st.markdown(
            f"""
            - **Prediction type:** `{pred_type}` (not an official CPCB forecast)
            - **Forecast horizon:** `{forecast.get("forecast_horizon", "next_day (+1d / 24h)")}`
            - **Forecast target timestamp (IST):** `{forecast.get("forecast_target_ist", "N/A")}`
            - **Forecast generated at (IST):** `{forecast.get("forecast_generated_at_ist", "N/A")}`
            - **Latest input observation (IST):** `{forecast.get("latest_observation_ist", "N/A")}`
            - **Model:** `{fc_model}` | Version: `{fc_ver}`
            - **Weather forecast input:** `{forecast.get("weather_forecast", "off")}`
            """
        )
        if forecast.get("model_unproven"):
            st.warning("This model forecast is marked as unproven by the API.")
        st.info(forecast.get("note", "Model estimate only, not an official CPCB forecast."))
    else:
        st.warning(f"Live API forecast unavailable: {forecast_error}")
        cached_fc = read_json(mon_dir / "latest_forecast.json")
        if cached_fc:
            st.caption(
                "Showing last locally saved forecast (`data/monitoring/latest_forecast.json`):"
            )
            st.json(cached_fc)

# D. MODEL PERFORMANCE
with performance_tab:
    st.subheader("Model Performance & Baseline Comparison")
    st.write(
        "Metrics below come from chronological expanding-window walk-forward validation on unseen "
        "future folds. They summarize historical out-of-sample accuracy and do **not** guarantee "
        "future prediction accuracy."
    )

    results = (
        training_report.get("results", {})
        if isinstance(training_report.get("results"), dict)
        else {}
    )
    gate = training_report.get("gate", {}) if isinstance(training_report.get("gate"), dict) else {}

    if training_report:
        t_start = training_report.get("train_start", "N/A")
        t_end = training_report.get("train_end", "N/A")
        n_rows = training_report.get("n_rows", "N/A")
        n_folds = training_report.get("n_folds", "N/A")
        st.caption(
            f"Dataset: {training_report.get('dataset', 'CPCB')} | "
            f"Target: {training_report.get('target_definition', 'AQI(t+1)')} | "
            f"History: {t_start} -> {t_end} ({n_rows} days, {n_folds} folds)"
        )

    xgb = results.get("xgboost", {}) if isinstance(results.get("xgboost"), dict) else {}
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("XGBoost MAE", number(xgb.get("mae"), 2))
    m2.metric("XGBoost RMSE", number(xgb.get("rmse"), 2))
    m3.metric("XGBoost R²", number(xgb.get("r2"), 3))
    m4.metric(
        "Skill vs Persistence",
        f"{float(xgb['skill_vs_persistence']) * 100:+.1f}%"
        if safe_metric(xgb.get("skill_vs_persistence"))
        else "N/A",
    )

    rows = []
    for name, res in results.items():
        if not isinstance(res, dict):
            continue
        rows.append(
            {
                "Model": name,
                "MAE": res.get("mae"),
                "RMSE": res.get("rmse"),
                "R²": res.get("r2"),
                "Skill vs Persistence (%)": (
                    float(res["skill_vs_persistence"]) * 100
                    if safe_metric(res.get("skill_vs_persistence"))
                    else None
                ),
                "Folds Won (%)": (
                    float(res["folds_won_pct"]) * 100
                    if safe_metric(res.get("folds_won_pct"))
                    else None
                ),
                "Fold RMSEs": str(res.get("fold_rmse", [])),
            }
        )
    if rows:
        comp_df = pd.DataFrame(rows).set_index("Model")
        st.dataframe(
            comp_df.style.format(
                {
                    "MAE": "{:.2f}",
                    "RMSE": "{:.2f}",
                    "R²": "{:.3f}",
                    "Skill vs Persistence (%)": "{:+.1f}%",
                    "Folds Won (%)": "{:.0f}%",
                },
                na_rep="N/A",
            ),
            use_container_width=True,
        )
        st.bar_chart(comp_df[["RMSE"]].apply(pd.to_numeric, errors="coerce").dropna())
    else:
        st.info("Training report (`data/monitoring/training_report.json`) is not available.")

    st.divider()
    st.subheader("Promotion Gate & Champion Integrity")
    g1, g2, g3, g4 = st.columns(4)
    g1.metric(
        "Measured Skill",
        f"{float(gate['skill']) * 100:+.1f}%" if safe_metric(gate.get("skill")) else "N/A",
    )
    g2.metric(
        "Min Skill Required",
        f"{float(gate['min_skill']) * 100:.1f}%" if safe_metric(gate.get("min_skill")) else "N/A",
    )
    g3.metric(
        "Folds Won",
        f"{float(gate['folds_won_pct']) * 100:.0f}%"
        if safe_metric(gate.get("folds_won_pct"))
        else "N/A",
    )
    g4.metric(
        "Gate Decision", "PROMOTED" if gate.get("promote") else ("REJECTED" if gate else "N/A")
    )
    ci = gate.get("skill_ci90", [])
    if isinstance(ci, list) and len(ci) == 2:
        ci_method = gate.get("ci_method", "")
        st.caption(f"90% block-bootstrap skill CI: `[{ci[0]:+.4f}, {ci[1]:+.4f}]` ({ci_method})")

    if model_file.exists() and metadata.get("model_sha256"):
        actual_sha = hashlib.sha256(model_file.read_bytes()).hexdigest()
        sha_ok = actual_sha == metadata.get("model_sha256")
        if sha_ok:
            m_ver = metadata.get("model_version", "N/A")
            st.success(f"Champion verified: `{m_ver}` (SHA256 `{actual_sha[:12]}...`)")
        else:
            st.error("Champion model SHA256 mismatch!")
    else:
        st.warning("Champion model artifact or metadata is unavailable.")

# E. DATA QUALITY & PIPELINE
with quality_tab:
    st.subheader("Data Quality & Cleaning Summary")
    q1, q2, q3, q4 = st.columns(4)
    q1.metric(
        "Raw Rows (15-min CPCB)",
        f"{ingest_report.get('raw_rows_total', 'N/A'):,}" if ingest_report else "N/A",
    )
    q2.metric(
        "Processed Hourly Rows",
        f"{quality_report.get('rows', 'N/A'):,}" if quality_report else "N/A",
    )
    q3.metric(
        "Cleaned Hourly Rows",
        f"{cleaning_report.get('rows', 'N/A'):,}" if cleaning_report else "N/A",
    )
    q4.metric(
        "Cells Cleaned",
        f"{cleaning_report.get('total_cells_removed', 'N/A'):,}" if cleaning_report else "N/A",
    )

    q5, q6, q7, q8 = st.columns(4)
    q5.metric(
        "Duplicate Hours Merged",
        str(
            ingest_report.get(
                "duplicate_hourly_timestamps_merged",
                quality_report.get("duplicate_timestamps", "N/A"),
            )
        ),
    )
    q6.metric(
        "Hours Dropped (<75% rule)",
        str(ingest_report.get("hours_dropped_below_min_fraction", "N/A")),
    )
    q7.metric(
        "Missing Hour Slots",
        f"{quality_report.get('missing_hour_slots', 'N/A'):,}" if quality_report else "N/A",
    )
    q8.metric("Out-of-Range Readings", str(quality_report.get("out_of_range_total", "N/A")))

    if quality_report.get("warnings"):
        for w in quality_report["warnings"]:
            st.warning(w)
    if cleaning_report:
        with st.expander("Cleaning report details"):
            st.json(cleaning_report)

    st.divider()
    st.subheader("Pipeline Execution Status")
    expected_stages = [
        "refresh",
        "ingestion",
        "validation",
        "cleaning",
        "aqi_calculation",
        "feature_generation",
        "evaluation",
        "model_training",
        "promotion",
        "drift",
        "forecast_generation",
    ]
    recorded = (
        pipeline_status.get("stages", {}) if isinstance(pipeline_status.get("stages"), dict) else {}
    )
    stage_rows = []
    for stg in expected_stages:
        info = recorded.get(stg)
        if isinstance(info, dict):
            stage_rows.append(
                {
                    "Stage": stg,
                    "Status": info.get("status", "unknown"),
                    "Updated (IST)": info.get("updated_at_ist", "N/A"),
                    "Details": json.dumps(info.get("details", {})),
                }
            )
        else:
            stage_rows.append(
                {"Stage": stg, "Status": "not_recorded", "Updated (IST)": "N/A", "Details": ""}
            )
    st.dataframe(pd.DataFrame(stage_rows), hide_index=True, use_container_width=True)
    if not recorded:
        st.info(
            "No `data/monitoring/pipeline_status.json` recorded yet. "
            "Run the pipeline commands to populate live stage statuses."
        )

    if promotion_result:
        promo_flag = promotion_result.get("promoted")
        promo_reason = promotion_result.get("reason")
        st.caption(f"Promotion gate result: promoted=`{promo_flag}` — {promo_reason}")
    if drift_report:
        share_f = drift_report.get("share_flagged")
        feat_s = drift_report.get("features_scored")
        drift_flag = drift_report.get("drift_detected")
        st.caption(f"Feature drift: {share_f} of {feat_s} flagged (`drift_detected={drift_flag}`)")

    st.divider()
    st.subheader("3-Tier Source Refresh & Checksum Manifest")
    if source_manifest and isinstance(source_manifest.get("sources"), dict):
        src_rows = []
        for tier_key, info in source_manifest["sources"].items():
            if not isinstance(info, dict):
                continue
            sha = info.get("sha256")
            if not sha and isinstance(info.get("files"), list) and info["files"]:
                last_sha = info["files"][-1].get("sha256", "")[:10]
                sha = f"{len(info['files'])} files (latest: {last_sha}...)"
            elif isinstance(sha, str):
                sha = f"{sha[:12]}..."
            src_rows.append(
                {
                    "Source Tier": tier_key,
                    "Official CPCB": info.get("is_official_cpcb"),
                    "Status": info.get("status", "unknown"),
                    "Latest Source Timestamp (IST)": info.get("latest_source_timestamp_ist", "N/A"),
                    "Preserved Prior": info.get("preserved_previous", False),
                    "SHA256": sha or "N/A",
                }
            )
        st.dataframe(pd.DataFrame(src_rows), hide_index=True, use_container_width=True)
        if refresh_report.get("warnings"):
            for w in refresh_report["warnings"]:
                st.warning(w)
    else:
        st.info(
            "No `data/monitoring/source_manifest.json` yet. Run `python -m aeroai.cli refresh`."
        )

# F. API & MONITORING
with services_tab:
    st.subheader("FastAPI Service Health & Metrics")
    a1, a2 = st.columns(2)
    with a1:
        if health:
            st.success(f"FastAPI `/health`: {health}")
        else:
            st.error(f"FastAPI `/health` unavailable: {health_error}")
    with a2:
        if ready:
            st.success(
                f"FastAPI `/ready`: {ready.get('status')} (model `{ready.get('model_version')}`)"
            )
        else:
            st.warning(f"FastAPI `/ready` unavailable: {ready_error}")

    metrics_text, metrics_err = fetch_text(f"{API_URL}/metrics/")
    if metrics_text:
        parsed = parse_prometheus_metrics(metrics_text)
        pm1, pm2, pm3, pm4 = st.columns(4)
        pm1.metric("Requests Total", number(parsed.get("aeroai_requests_total"), 0))
        pm2.metric("Predictions Total", number(parsed.get("aeroai_forecast_predictions_total"), 0))
        pm3.metric("Last Forecast AQI", number(parsed.get("aeroai_last_forecast_aqi"), 1))
        pm4.metric("API Data Age (days)", number(parsed.get("aeroai_data_age_days"), 0))
    else:
        st.info(f"API `/metrics/` unavailable: {metrics_err}")

    st.divider()
    st.subheader("Prometheus, Grafana, and MLflow")
    p_txt, p_err = fetch_text(f"{PROMETHEUS_URL}/-/healthy")
    g_txt, g_err = fetch_text(f"{GRAFANA_URL}/api/health")
    mlflow_uri = cfg.get("mlflow", {}).get("tracking_uri", "")
    mlflow_parsed = urlparse(mlflow_uri) if mlflow_uri else None
    mlflow_status = "disabled"
    if cfg.get("mlflow", {}).get("enabled"):
        if mlflow_parsed and mlflow_parsed.scheme in {"http", "https"}:
            _, ml_err = fetch_text(mlflow_uri)
            mlflow_status = (
                f"reachable ({mlflow_uri})" if ml_err is None else f"server unreachable ({ml_err})"
            )
        else:
            mlflow_status = f"local ({mlflow_uri})"

    s1, s2, s3 = st.columns(3)
    s1.metric("Prometheus", "Healthy" if p_txt is not None else "Unavailable")
    if p_err:
        s1.caption(p_err)
    s2.metric("Grafana", "Healthy" if g_txt is not None else "Unavailable")
    if g_err:
        s2.caption(g_err)
    s3.metric(
        "MLflow",
        "Available" if "reachable" in mlflow_status or "local" in mlflow_status else "Unavailable",
    )
    s3.caption(mlflow_status)

    runs = read_local_mlflow_runs(ROOT / "data" / "mlflow" / "mlflow.db")
    if runs:
        st.markdown("**Recent Local MLflow Runs (`data/mlflow/mlflow.db`)**")
        st.dataframe(pd.DataFrame(runs), hide_index=True, use_container_width=True)
    else:
        st.info("No local MLflow runs found in `data/mlflow/mlflow.db`.")
