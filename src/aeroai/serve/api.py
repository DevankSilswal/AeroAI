"""FastAPI service: /health, /ready, /forecast, /status, /metrics (Prometheus)."""

from __future__ import annotations

import hmac
import json
import logging
import os
import time
from pathlib import Path

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException
from prometheus_client import Counter, Gauge, Histogram, make_asgi_app
from pydantic import BaseModel

from aeroai.config import load_config, resolve
from aeroai.forecast import generate_forecast, load_verified_champion, resolve_optional
from aeroai.timeutil import assess_freshness, latest_complete_hour, now_ist

logger = logging.getLogger(__name__)

REQS = Counter("aeroai_requests_total", "HTTP requests", ["endpoint", "status"])
LAT = Histogram("aeroai_request_seconds", "Request latency", ["endpoint"])
PREDICTIONS_TOTAL = Counter("aeroai_forecast_predictions_total", "Successful AQI forecasts served")
FORECAST_ERRORS = Counter("aeroai_forecast_errors_total", "Forecast endpoint errors", ["reason"])
LAST_AQI = Gauge("aeroai_last_forecast_aqi", "Most recent next-day AQI forecast")
DATA_AGE = Gauge("aeroai_data_age_days", "Age of the newest observation in IST calendar days")
DATA_FRESHNESS = Gauge(
    "aeroai_data_freshness_status",
    "Dataset freshness (1=current, 0.5=incomplete, 0=stale_or_invalid)",
)
DATA_QUALITY_OK = Gauge(
    "aeroai_data_quality_ok", "Latest hourly quality validation gate status (1=ok, 0=fail)"
)
PIPELINE_OK = Gauge(
    "aeroai_pipeline_ok", "Latest pipeline execution status (1=ok, 0=fail_or_incomplete)"
)
DRIFT_SHARE = Gauge(
    "aeroai_drift_share_flagged",
    "Share of features beyond their noise threshold (latest drift report)",
)
FC_FAIL = Counter("aeroai_forecast_weather_failures_total", "Live weather-forecast fetch failures")


class HealthResponse(BaseModel):
    status: str


class ReadyResponse(BaseModel):
    status: str
    timezone: str
    current_time_ist: str
    latest_observation_ist: str | None
    latest_complete_hour_ist: str | None
    data_age_days: int
    data_age_hours: float | None
    freshness_status: str
    model_name: str
    model_version: str
    model_trained_at: str | None
    model_sha256_verified: bool


class ForecastResponse(BaseModel):
    forecast_generated_at_ist: str
    timezone: str
    forecast_for: str
    forecast_target_ist: str
    forecast_horizon: str
    horizon_days: int
    horizon_hours: int
    based_on_data_through: str
    latest_observation_ist: str | None
    latest_complete_hour_ist: str | None
    data_age_days: int
    data_age_hours: float | None
    freshness_status: str
    is_stale: bool
    predicted_aqi: float
    category: str
    model_name: str
    model_version: str
    model_trained_at: str | None
    model_sha256: str | None
    weather_forecast: str
    weather_forecast_failures: int
    model_unproven: bool
    prediction_type: str
    is_official_cpcb_forecast: bool
    note: str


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
    cfg = load_config()
    meta, model = load_verified_champion(cfg)
    return cfg, meta, model


def _read_json_safe(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _refresh_monitoring_gauges(cfg: dict) -> None:
    mon = resolve(cfg, "monitoring_dir")
    drift_rep = _read_json_safe(mon / "drift_report.json")
    share = drift_rep.get("share_flagged")
    if isinstance(share, (int, float)):
        DRIFT_SHARE.set(float(share))

    quality_rep = _read_json_safe(mon / "quality_report.json")
    if quality_rep:
        DATA_QUALITY_OK.set(1.0 if quality_rep.get("ok") else 0.0)

    pipe_rep = _read_json_safe(mon / "pipeline_status.json")
    stages = pipe_rep.get("stages", {})
    if isinstance(stages, dict) and stages:
        failed = any(isinstance(v, dict) and v.get("status") == "failed" for v in stages.values())
        PIPELINE_OK.set(0.0 if failed else 1.0)


def _freshness_gauge_value(status: str) -> float:
    if status == "current":
        return 1.0
    if status == "incomplete":
        return 0.5
    return 0.0


@app.get("/health", response_model=HealthResponse)
def health():
    return {"status": "ok"}


@app.get("/ready", response_model=ReadyResponse)
def ready():
    """Readiness probe: verified champion, readable datasets, and non-stale IST data."""
    t0 = time.time()
    try:
        cfg, meta, _ = _load()
        daily_path = resolve(cfg, "daily")
        if not daily_path.is_file():
            raise FileNotFoundError("daily AQI dataset is missing")
        daily = pd.read_parquet(daily_path)
        if daily.empty or "AQI" not in daily.columns or daily["AQI"].dropna().empty:
            raise ValueError("daily AQI dataset is empty or missing valid AQI")

        q = cfg.get("quality", {})
        cleaning_on = bool(q.get("cleaning", {}).get("enabled", False))
        hourly_path = (
            resolve_optional(cfg, "hourly_clean", "data/processed/hourly_clean.parquet")
            if cleaning_on
            else resolve_optional(cfg, "hourly", "data/processed/hourly.parquet")
        )
        if hourly_path.is_file():
            hourly = pd.read_parquet(hourly_path)
            latest_obs = (
                pd.Timestamp(hourly.index.max())
                if not hourly.empty
                else pd.Timestamp(daily.index.max())
            )
            comp_hour = latest_complete_hour(hourly) if not hourly.empty else latest_obs
        else:
            latest_obs = pd.Timestamp(daily["AQI"].dropna().index.max())
            comp_hour = latest_obs

        max_stale = int(q.get("max_stale_days", 3))
        freshness = assess_freshness(
            latest_observation=latest_obs,
            latest_complete=comp_hour,
            max_stale_days=max_stale,
        )
        _refresh_monitoring_gauges(cfg)
        if freshness["data_age_days"] is not None:
            DATA_AGE.set(freshness["data_age_days"])
        DATA_FRESHNESS.set(_freshness_gauge_value(freshness["freshness_status"]))

        if freshness["is_future"]:
            REQS.labels("ready", "503").inc()
            raise HTTPException(503, freshness["warnings"][0])
        if freshness["is_stale"]:
            REQS.labels("ready", "503").inc()
            raise HTTPException(503, f"latest data is {freshness['data_age_days']} days old")

        REQS.labels("ready", "200").inc()
        LAT.labels("ready").observe(time.time() - t0)
        return ReadyResponse(
            status="ready",
            timezone="Asia/Kolkata",
            current_time_ist=freshness["current_time_ist"],
            latest_observation_ist=freshness["latest_observation_ist"],
            latest_complete_hour_ist=freshness["latest_complete_hour_ist"],
            data_age_days=freshness["data_age_days"],
            data_age_hours=freshness["data_age_hours"],
            freshness_status=freshness["freshness_status"],
            model_name=meta.get("model_name", "xgboost"),
            model_version=meta.get("model_version", f"v2-{meta.get('data_end', 'unknown')}"),
            model_trained_at=meta.get("trained_at"),
            model_sha256_verified=True,
        )
    except HTTPException:
        raise
    except (FileNotFoundError, ValueError, OSError) as exc:
        REQS.labels("ready", "503").inc()
        raise HTTPException(503, f"AeroAI is not ready: {exc}") from None


@app.get("/forecast", response_model=ForecastResponse, dependencies=[Depends(require_key)])
def forecast():
    t0 = time.time()
    try:
        cfg, meta, model = _load()
    except (FileNotFoundError, ValueError, OSError) as exc:
        REQS.labels("forecast", "503").inc()
        FORECAST_ERRORS.labels("champion_invalid").inc()
        raise HTTPException(503, f"champion unavailable or invalid: {exc}") from None

    try:
        payload = generate_forecast(cfg, meta=meta, model=model, allow_live_weather=True)
    except FileNotFoundError as exc:
        REQS.labels("forecast", "503").inc()
        FORECAST_ERRORS.labels("missing_data").inc()
        raise HTTPException(503, f"required dataset unavailable: {exc}") from None
    except ValueError as exc:
        msg = str(exc)
        status = (
            422
            if ("future" in msg.lower() or "schema" in msg.lower() or "nan" in msg.lower())
            else 503
        )
        REQS.labels("forecast", str(status)).inc()
        FORECAST_ERRORS.labels("invalid_input").inc()
        raise HTTPException(status, msg) from None
    except OSError as exc:
        REQS.labels("forecast", "503").inc()
        FORECAST_ERRORS.labels("io_error").inc()
        raise HTTPException(503, f"dataset read failure: {exc}") from None

    _refresh_monitoring_gauges(cfg)
    if payload.get("data_age_days") is not None:
        DATA_AGE.set(payload["data_age_days"])
    DATA_FRESHNESS.set(_freshness_gauge_value(payload["freshness_status"]))
    if payload.get("weather_forecast_failures"):
        FC_FAIL.inc(payload["weather_forecast_failures"])

    if payload["is_stale"]:
        REQS.labels("forecast", "503").inc()
        FORECAST_ERRORS.labels("stale_data").inc()
        raise HTTPException(
            503, f"latest data is {payload['data_age_days']} days old; forecast blocked"
        )

    LAST_AQI.set(payload["predicted_aqi"])
    PREDICTIONS_TOTAL.inc()
    REQS.labels("forecast", "200").inc()
    LAT.labels("forecast").observe(time.time() - t0)
    logger.info(
        "Forecast generated: for=%s aqi=%.1f model=%s age_days=%s",
        payload["forecast_for"],
        payload["predicted_aqi"],
        payload["model_version"],
        payload["data_age_days"],
    )
    return ForecastResponse(**payload)


@app.get("/status")
def status():
    """Read-only operational status summary (no secrets exposed)."""
    cfg = load_config()
    mon = resolve(cfg, "monitoring_dir")
    _refresh_monitoring_gauges(cfg)
    return {
        "timezone": "Asia/Kolkata",
        "current_time_ist": now_ist().isoformat(),
        "station": cfg.get("station", {}),
        "quality_report": _read_json_safe(mon / "quality_report.json"),
        "cleaning_report": _read_json_safe(mon / "cleaning_report.json"),
        "promotion_result": _read_json_safe(mon / "promotion_result.json"),
        "pipeline_status": _read_json_safe(mon / "pipeline_status.json"),
        "refresh_report": _read_json_safe(mon / "refresh_report.json"),
        "source_manifest": _read_json_safe(mon / "source_manifest.json"),
    }
