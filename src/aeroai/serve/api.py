"""FastAPI service: /health, /forecast (API-key protected), /metrics (Prometheus)."""

from __future__ import annotations

import hmac
import json
import os
import time
from datetime import timedelta

import pandas as pd
import requests
from fastapi import Depends, FastAPI, Header, HTTPException
from prometheus_client import Counter, Gauge, Histogram, make_asgi_app
from xgboost import XGBRegressor

from aeroai.aqi import aqi_category
from aeroai.config import load_config, resolve
from aeroai.features import build_features, daily_weather
from aeroai.ingest.weather import fetch_tomorrow_forecast

REQS = Counter("aeroai_requests_total", "HTTP requests", ["endpoint", "status"])
LAT = Histogram("aeroai_request_seconds", "Request latency", ["endpoint"])
LAST_AQI = Gauge("aeroai_last_forecast_aqi", "Most recent next-day AQI forecast")
DATA_AGE = Gauge("aeroai_data_age_days", "Age of the newest daily observation")
DRIFT_SHARE = Gauge(
    "aeroai_drift_share_flagged",
    "Share of features beyond their noise threshold (latest drift report)",
)

FC_FAIL = Counter("aeroai_forecast_weather_failures_total", "Live weather-forecast fetch failures")

app = FastAPI(title="AeroAI", version="2.0.0")
app.mount("/metrics", make_asgi_app())


def require_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = os.environ.get("AEROAI_API_KEY")
    if not expected:
        if os.environ.get("AEROAI_ENV") == "dev":
            return
        raise HTTPException(503, "API key not configured")
    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(401, "invalid API key")


def _load():
    """Load only a checksum-verified champion model; fail closed on corruption."""
    import hashlib

    cfg = load_config()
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
    return cfg, meta, model


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    """Readiness probe: a verified champion and a readable daily dataset must exist."""
    try:
        cfg, meta, _ = _load()
        daily_path = resolve(cfg, "daily")
        if not daily_path.is_file():
            raise FileNotFoundError("daily AQI dataset is missing")
        daily = pd.read_parquet(daily_path)
        if daily.empty or "AQI" not in daily.columns:
            raise ValueError("daily AQI dataset is empty or missing AQI")
        latest = pd.Timestamp(daily.index.max()).normalize()
        age = int((pd.Timestamp.now().normalize() - latest).days)
        if age > cfg["quality"]["max_stale_days"]:
            raise HTTPException(503, f"latest data is {age} days old")
        return {
            "status": "ready",
            "data_age_days": age,
            "model_trained_at": meta.get("trained_at"),
            "model_sha256_verified": True,
        }
    except (FileNotFoundError, ValueError, OSError) as exc:
        raise HTTPException(503, f"AeroAI is not ready: {exc}") from None


@app.get("/forecast", dependencies=[Depends(require_key)])
def forecast():
    t0 = time.time()
    try:
        cfg, meta, model = _load()
    except (FileNotFoundError, ValueError, OSError) as exc:
        REQS.labels("forecast", "503").inc()
        raise HTTPException(503, f"champion unavailable or invalid: {exc}") from None

    daily = pd.read_parquet(resolve(cfg, "daily"))
    wx_path = resolve(cfg, "weather_raw")
    wx = daily_weather(pd.read_parquet(wx_path)) if wx_path.exists() else None
    f = cfg["features"]
    fc, fc_status = None, "off"
    if cfg.get("forecast_weather", {}).get("enabled"):
        try:
            fc = daily_weather(
                fetch_tomorrow_forecast(cfg["station"]["lat"], cfg["station"]["lon"]), prefix="fc_"
            )
            fc_status = "live"
        except requests.RequestException:
            FC_FAIL.inc()
            fc_status = "unavailable"  # the model tolerates missing features (trees handle NaN)
    X, _ = build_features(daily, f["lags"], f["roll_windows"], f["diwali_dates"], wx, fc)

    last_day = X.index.max()
    age = (pd.Timestamp.now().normalize() - last_day).days
    DATA_AGE.set(age)
    if age > cfg["quality"]["max_stale_days"]:
        REQS.labels("forecast", "503").inc()
        raise HTTPException(503, f"latest data is {age} days old; forecast blocked")

    row = X.reindex(columns=meta["features"]).loc[[last_day]]
    pred = float(model.predict(row)[0])
    LAST_AQI.set(pred)

    drift_file = resolve(cfg, "monitoring_dir") / "drift_report.json"
    if drift_file.exists():
        share = json.loads(drift_file.read_text()).get("share_flagged")
        if share is not None:
            DRIFT_SHARE.set(share)

    REQS.labels("forecast", "200").inc()
    LAT.labels("forecast").observe(time.time() - t0)
    return {
        "forecast_for": str((last_day + timedelta(days=1)).date()),
        "predicted_aqi": round(pred, 1),
        "category": str(aqi_category(pd.Series([pred])).iloc[0]),
        "based_on_data_through": str(last_day.date()),
        "model_trained_at": meta["trained_at"],
        "weather_forecast": fc_status,
        "model_unproven": bool(meta.get("gate", {}).get("forced", False)),
        "note": "Model estimate of CPCB-method daily AQI, not an official CPCB forecast.",
    }
