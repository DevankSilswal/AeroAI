"""Shared champion verification and next-day AQI forecast generation."""

from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path

import pandas as pd
import requests
from xgboost import XGBRegressor

from aeroai.aqi import aqi_category, hourly_derived_aqi
from aeroai.config import ROOT, resolve
from aeroai.features import build_features, daily_weather
from aeroai.ingest.weather import fetch_tomorrow_forecast
from aeroai.timeutil import (
    assess_freshness,
    forecast_target_from_input,
    latest_complete_hour,
    now_ist,
)


def resolve_optional(cfg: dict, key: str, default_rel: str) -> Path:
    paths = cfg.get("paths", {})
    if key in paths:
        return resolve(cfg, key)
    return ROOT / default_rel


def load_verified_champion(cfg: dict) -> tuple[dict, XGBRegressor]:
    """Load and SHA256-verify the champion XGBoost model; fail closed on corruption."""
    model_dir = resolve(cfg, "model_dir")
    model_path = model_dir / "model.json"
    metadata_path = model_dir / "metadata.json"
    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected = meta.get("model_sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError("champion metadata has no valid model_sha256")
    actual = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if not hmac.compare_digest(expected.lower(), actual):
        raise ValueError("champion model SHA256 verification failed")
    features = meta.get("features")
    if (
        not isinstance(features, list)
        or not features
        or not all(isinstance(name, str) and name for name in features)
    ):
        raise ValueError("champion metadata has an invalid feature schema")

    model = XGBRegressor()
    model.load_model(model_path)
    return meta, model


def load_feature_inputs(
    cfg: dict,
    *,
    allow_live_weather: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame, str, int]:
    """Load daily, hourly, and feature matrix X consistent between training and inference."""
    daily = pd.read_parquet(resolve(cfg, "daily"))
    if daily.empty or "AQI" not in daily.columns:
        raise ValueError("daily AQI dataset is empty or missing AQI")

    q = cfg.get("quality", {})
    cleaning_on = bool(q.get("cleaning", {}).get("enabled", False))
    hourly_path = (
        resolve_optional(cfg, "hourly_clean", "data/processed/hourly_clean.parquet")
        if cleaning_on
        else resolve_optional(cfg, "hourly", "data/processed/hourly.parquet")
    )
    hourly = pd.read_parquet(hourly_path) if hourly_path.exists() else None
    hourly_aqi_path = resolve_optional(cfg, "hourly_aqi", "data/processed/hourly_aqi.parquet")
    hourly_aqi = pd.read_parquet(hourly_aqi_path) if hourly_aqi_path.exists() else None
    if hourly is not None and hourly_aqi is None:
        hourly_aqi = hourly_derived_aqi(
            hourly,
            q.get("min_hours_24h", 16),
            q.get("min_hours_8h", 6),
            q.get("min_pollutants", 3),
        )

    wx_path = resolve_optional(cfg, "weather_raw", "data/raw/weather_hourly.parquet")
    wx = daily_weather(pd.read_parquet(wx_path)) if wx_path.exists() else None

    fc = None
    fc_status = "off"
    fc_failures = 0
    if cfg.get("forecast_weather", {}).get("enabled"):
        fc_path = resolve_optional(cfg, "forecast_raw", "data/raw/forecast_prev1.parquet")
        cached_fc = (
            daily_weather(pd.read_parquet(fc_path), prefix="fc_") if fc_path.exists() else None
        )
        if allow_live_weather:
            try:
                live_fc = daily_weather(
                    fetch_tomorrow_forecast(cfg["station"]["lat"], cfg["station"]["lon"]),
                    prefix="fc_",
                )
                fc = live_fc.combine_first(cached_fc) if cached_fc is not None else live_fc
                fc_status = "live"
            except requests.RequestException:
                fc_failures = 1
                fc = cached_fc
                fc_status = "cached" if cached_fc is not None else "unavailable"
        else:
            fc = cached_fc
            fc_status = "cached" if cached_fc is not None else "unavailable"

    f = cfg["features"]
    X, _ = build_features(
        daily,
        f["lags"],
        f["roll_windows"],
        f["diwali_dates"],
        wx,
        fc,
        hourly=hourly,
        hourly_aqi=hourly_aqi,
    )
    return daily, hourly, X, fc_status, fc_failures


def generate_forecast(
    cfg: dict,
    *,
    meta: dict | None = None,
    model: XGBRegressor | None = None,
    allow_live_weather: bool = True,
    now=None,
) -> dict:
    """Validate inputs/freshness/schema and return a next-day forecast payload."""
    if meta is None or model is None:
        meta, model = load_verified_champion(cfg)

    daily, hourly, X, fc_status, fc_failures = load_feature_inputs(
        cfg, allow_live_weather=allow_live_weather
    )
    cur_ist = now_ist(now)

    valid_days = daily.index[daily["AQI"].notna()]
    if len(valid_days) == 0:
        raise ValueError("daily dataset contains no valid AQI observations")
    last_day = pd.Timestamp(valid_days.max())

    if hourly is not None and not hourly.empty:
        latest_obs_ts = pd.Timestamp(hourly.index.max())
        comp_hour = latest_complete_hour(hourly)
    else:
        latest_obs_ts = last_day
        comp_hour = last_day

    max_stale = int(cfg.get("quality", {}).get("max_stale_days", 3))
    freshness = assess_freshness(
        latest_observation=latest_obs_ts,
        latest_complete=comp_hour,
        now=cur_ist,
        max_stale_days=max_stale,
    )
    if freshness["is_future"]:
        raise ValueError(freshness["warnings"][0])

    # Target date is calculated strictly from the latest valid input date, never now()
    target_info = forecast_target_from_input(last_day, horizon_days=1, now=cur_ist)

    if last_day not in X.index:
        raise ValueError(f"Latest valid input date {last_day.date()} missing from feature matrix")

    required_features = list(meta["features"])
    missing_core = [
        c for c in required_features if c not in X.columns and not c.startswith(("fc_", "wx_"))
    ]
    if missing_core:
        raise ValueError(f"Feature schema mismatch; missing columns: {missing_core[:5]}")

    row = X.reindex(columns=required_features).loc[[last_day]]
    if row["AQI"].isna().any():
        raise ValueError(f"Required input AQI is NaN on {last_day.date()}")

    pred = float(model.predict(row)[0])
    category = str(aqi_category(pd.Series([pred])).iloc[0])

    return {
        "forecast_generated_at_ist": cur_ist.isoformat(),
        "timezone": "Asia/Kolkata",
        "forecast_for": target_info["forecast_for"],
        "forecast_target_ist": target_info["forecast_target_ist"],
        "forecast_horizon": target_info["forecast_horizon"],
        "horizon_days": target_info["horizon_days"],
        "horizon_hours": target_info["horizon_hours"],
        "based_on_data_through": target_info["based_on_data_through"],
        "latest_observation_ist": freshness["latest_observation_ist"],
        "latest_complete_hour_ist": freshness["latest_complete_hour_ist"],
        "data_age_days": freshness["data_age_days"],
        "data_age_hours": freshness["data_age_hours"],
        "freshness_status": freshness["freshness_status"],
        "is_stale": freshness["is_stale"],
        "predicted_aqi": round(pred, 1),
        "category": category,
        "model_name": meta.get("model_name", "xgboost"),
        "model_version": meta.get("model_version", f"v2-{meta.get('data_end', 'unknown')}"),
        "model_trained_at": meta.get("trained_at"),
        "model_sha256": meta.get("model_sha256"),
        "weather_forecast": fc_status,
        "weather_forecast_failures": fc_failures,
        "model_unproven": bool(meta.get("gate", {}).get("forced", False)),
        "prediction_type": "model_estimate",
        "is_official_cpcb_forecast": False,
        "note": (
            "Model estimate of next-day CPCB-method daily AQI derived from hourly "
            "observations, not an official CPCB forecast."
        ),
    }
