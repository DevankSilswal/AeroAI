"""aeroai CLI: ingest -> clean -> weather -> build -> train -> drift -> forecast."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from aeroai.aqi import daily_aqi, hourly_derived_aqi
from aeroai.config import ROOT, load_config, resolve
from aeroai.features import build_features, daily_weather
from aeroai.forecast import generate_forecast, resolve_optional
from aeroai.timeutil import now_ist
from aeroai.validate import validate_hourly

load_dotenv(ROOT / ".env")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def _record_stage(cfg: dict, stage: str, status: str, details: dict | None = None) -> None:
    """Persist actual stage execution status in data/monitoring/pipeline_status.json."""
    mon = resolve(cfg, "monitoring_dir")
    mon.mkdir(parents=True, exist_ok=True)
    path = mon / "pipeline_status.json"
    if path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                payload = {}
        except (OSError, json.JSONDecodeError):
            payload = {}
    else:
        payload = {}

    stages = payload.setdefault("stages", {})
    stages[stage] = {
        "status": status,
        "updated_at_ist": now_ist().isoformat(),
        "details": details or {},
    }
    payload["timezone"] = "Asia/Kolkata"
    payload["last_updated_ist"] = now_ist().isoformat()
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def cmd_ingest(cfg, args=None):
    from aeroai.ingest.cpcb import load_cpcb_dir_with_report

    mon = resolve(cfg, "monitoring_dir")
    mon.mkdir(parents=True, exist_ok=True)
    hourly, ingest_report = load_cpcb_dir_with_report(
        resolve(cfg, "raw_cpcb_dir"), cfg["ingest"]["min_fraction"]
    )
    (mon / "ingest_report.json").write_text(json.dumps(ingest_report, indent=2), encoding="utf-8")
    _record_stage(
        cfg,
        "ingestion",
        "success",
        {
            "raw_rows_total": ingest_report["raw_rows_total"],
            "hourly_rows_output": ingest_report["hourly_rows_output"],
            "files_count": ingest_report["files_count"],
        },
    )

    try:
        report = validate_hourly(
            hourly,
            cfg["quality"]["max_missing_pct"],
            max_stale_days=cfg["quality"]["max_stale_days"],
        )
    except Exception as exc:
        _record_stage(cfg, "validation", "failed", {"error": str(exc)})
        raise

    report["raw_rows_total"] = ingest_report["raw_rows_total"]
    report["duplicate_hourly_timestamps_merged"] = ingest_report[
        "duplicate_hourly_timestamps_merged"
    ]
    report["hours_dropped_below_min_fraction"] = ingest_report["hours_dropped_below_min_fraction"]

    out = resolve(cfg, "hourly")
    out.parent.mkdir(parents=True, exist_ok=True)
    hourly.to_parquet(out)
    (mon / "quality_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _record_stage(
        cfg,
        "validation",
        "success",
        {
            "rows": report["rows"],
            "freshness_status": report["freshness_status"],
            "data_age_days": report["data_age_days"],
            "solar_peak_hour": report["solar_peak_hour"],
        },
    )
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "rows",
                    "start",
                    "end",
                    "latest_complete_hour",
                    "data_age_days",
                    "freshness_status",
                    "solar_peak_hour",
                    "warnings",
                )
            },
            indent=2,
        )
    )


def cmd_weather(cfg, args=None):
    from aeroai.ingest.weather import fetch_weather

    hourly = pd.read_parquet(resolve(cfg, "hourly"))
    wx = fetch_weather(
        cfg["station"]["lat"],
        cfg["station"]["lon"],
        str(hourly.index.min().date()),
        str(hourly.index.max().date()),
    )
    out = resolve(cfg, "weather_raw")
    out.parent.mkdir(parents=True, exist_ok=True)
    wx.to_parquet(out)
    print(f"weather rows: {len(wx)}")
    if cfg.get("forecast_weather", {}).get("enabled"):
        from aeroai.ingest.weather import fetch_previous_day1

        start = max(hourly.index.min().normalize(), pd.Timestamp(cfg["forecast_weather"]["start"]))
        end = hourly.index.max().normalize() + pd.Timedelta(days=1)
        fc = fetch_previous_day1(
            cfg["station"]["lat"], cfg["station"]["lon"], str(start.date()), str(end.date())
        )
        out = resolve(cfg, "forecast_raw")
        fc.to_parquet(out)
        print(f"day-ahead forecast rows: {len(fc)} ({fc.index.min()} -> {fc.index.max()})")
    _record_stage(cfg, "weather", "success", {"weather_rows": int(len(wx))})


def cmd_clean(cfg, args=None):
    from aeroai.clean import clean_hourly

    hourly = pd.read_parquet(resolve(cfg, "hourly"))
    cleaned, report = clean_hourly(hourly, cfg)
    cleaned.to_parquet(resolve(cfg, "hourly_clean"))
    mon = resolve(cfg, "monitoring_dir")
    mon.mkdir(parents=True, exist_ok=True)
    (mon / "cleaning_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _record_stage(
        cfg,
        "cleaning",
        "success",
        {"rows": report["rows"], "total_cells_removed": report["total_cells_removed"]},
    )
    print(json.dumps(report, indent=2))


def _load_hourly_for_features(cfg: dict) -> pd.DataFrame | None:
    q = cfg.get("quality", {})
    cleaning_on = bool(q.get("cleaning", {}).get("enabled", False))
    p = (
        resolve_optional(cfg, "hourly_clean", "data/processed/hourly_clean.parquet")
        if cleaning_on
        else resolve_optional(cfg, "hourly", "data/processed/hourly.parquet")
    )
    if p.exists():
        return pd.read_parquet(p)
    fallback = resolve_optional(cfg, "hourly", "data/processed/hourly.parquet")
    return pd.read_parquet(fallback) if fallback.exists() else None


def cmd_build(cfg, args=None):
    q = cfg["quality"]
    path = resolve(cfg, "hourly_clean") if q["cleaning"]["enabled"] else resolve(cfg, "hourly")
    if q["cleaning"]["enabled"] and not path.exists():
        raise SystemExit(
            "quality.cleaning.enabled is true but hourly_clean.parquet does not "
            "exist yet; run `aeroai clean` first"
        )
    hourly = pd.read_parquet(path)
    hourly_aqi_df = hourly_derived_aqi(
        hourly, q["min_hours_24h"], q["min_hours_8h"], q["min_pollutants"]
    )
    hourly_aqi_path = resolve_optional(cfg, "hourly_aqi", "data/processed/hourly_aqi.parquet")
    hourly_aqi_path.parent.mkdir(parents=True, exist_ok=True)
    hourly_aqi_df.to_parquet(hourly_aqi_path)

    daily = daily_aqi(hourly, q["min_hours_24h"], q["min_hours_8h"], q["min_pollutants"])
    daily.to_parquet(resolve(cfg, "daily"))
    _record_stage(
        cfg,
        "aqi_calculation",
        "success",
        {
            "hourly_aqi_rows": int(hourly_aqi_df["hourly_derived_aqi"].notna().sum()),
            "daily_rows": int(len(daily)),
            "valid_daily_aqi_days": int(daily["AQI"].notna().sum()),
        },
    )

    X, y = _load_xy(cfg, hourly=hourly, hourly_aqi_df=hourly_aqi_df, daily=daily)
    feat_df = X.copy()
    feat_df[y.name] = y
    feat_path = resolve_optional(cfg, "features", "data/processed/features.parquet")
    feat_df.to_parquet(feat_path)

    lab = y.notna() & X["AQI"].notna()
    model_ready = feat_df.loc[lab].copy()
    mr_path = resolve_optional(cfg, "model_ready", "data/processed/model_ready.parquet")
    model_ready.to_parquet(mr_path)

    _record_stage(
        cfg,
        "feature_generation",
        "success",
        {
            "feature_rows": int(len(feat_df)),
            "model_ready_rows": int(len(model_ready)),
            "n_features": int(X.shape[1]),
        },
    )

    src = "cleaned" if q["cleaning"]["enabled"] else "raw"
    print(
        f"hourly_aqi valid: {int(hourly_aqi_df['hourly_derived_aqi'].notna().sum())}, "
        f"daily rows: {len(daily)}, valid AQI days: {int(daily['AQI'].notna().sum())} "
        f"(source: {src} hourly), model_ready rows: {len(model_ready)} ({X.shape[1]} features)"
    )


def _load_xy(
    cfg: dict,
    hourly: pd.DataFrame | None = None,
    hourly_aqi_df: pd.DataFrame | None = None,
    daily: pd.DataFrame | None = None,
):
    if daily is None:
        daily = pd.read_parquet(resolve(cfg, "daily"))
    if hourly is None:
        hourly = _load_hourly_for_features(cfg)
    if hourly_aqi_df is None:
        ha_path = resolve_optional(cfg, "hourly_aqi", "data/processed/hourly_aqi.parquet")
        if ha_path.exists():
            hourly_aqi_df = pd.read_parquet(ha_path)
        elif hourly is not None:
            q = cfg.get("quality", {})
            hourly_aqi_df = hourly_derived_aqi(
                hourly,
                q.get("min_hours_24h", 16),
                q.get("min_hours_8h", 6),
                q.get("min_pollutants", 3),
            )
    wx_path = resolve(cfg, "weather_raw")
    wx = daily_weather(pd.read_parquet(wx_path)) if wx_path.exists() else None
    fc = None
    fc_path = resolve(cfg, "forecast_raw")
    if cfg.get("forecast_weather", {}).get("enabled") and fc_path.exists():
        fc = daily_weather(pd.read_parquet(fc_path), prefix="fc_")
    f = cfg["features"]
    return build_features(
        daily,
        f["lags"],
        f["roll_windows"],
        f["diwali_dates"],
        wx,
        fc,
        hourly=hourly,
        hourly_aqi=hourly_aqi_df,
    )


def cmd_train(cfg, args=None):
    from aeroai import train as T

    X, y = _load_xy(cfg)
    sub = None
    if cfg["training"].get("subindex_experiment"):
        daily = pd.read_parquet(resolve(cfg, "daily"))
        cols = [c for c in daily.columns if c.endswith("_AQI") and c != "AQI"]
        sub = daily[cols].reindex(X.index).shift(-1)
    report = T.evaluate(X, y, cfg, sub_targets=sub)
    mon = resolve(cfg, "monitoring_dir")
    mon.mkdir(parents=True, exist_ok=True)
    report_path = mon / "training_report.json"

    for n, r in report["results"].items():
        print(
            f"{n:12s} RMSE={r['rmse']:7.2f} MAE={r['mae']:7.2f} R2={r['r2']:+.3f} "
            f"skill={r['skill_vs_persistence']:+.3f} folds={r['fold_rmse']}"
        )
    print("gate:", report["gate"])

    _record_stage(
        cfg,
        "evaluation",
        "success",
        {
            "n_folds": report["n_folds"],
            "n_rows": report["n_rows"],
            "xgboost_rmse": report["results"]["xgboost"]["rmse"],
            "persistence_rmse": report["results"]["persistence"]["rmse"],
            "promote": report["gate"]["promote"],
        },
    )

    forced = bool(getattr(args, "force_promote", False))
    candidate_only = bool(getattr(args, "candidate_only", False))
    model_dir = resolve(cfg, "model_dir")

    if candidate_only:
        import shutil

        model_dir = Path("models/candidate")
        shutil.rmtree(model_dir, ignore_errors=True)

    model_meta = None
    if report["gate"]["promote"] or forced:
        if forced and not report["gate"]["promote"]:
            report["gate"]["forced"] = True
            print("WARNING: --force-promote used although the gate failed (CI smoke test only).")
        p = T.fit_and_save_champion(X, y, cfg, report, model_dir, str(X.index.max().date()))
        model_meta = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
        print("CANDIDATE READY ->" if candidate_only else "PROMOTED ->", p)
        _record_stage(
            cfg,
            "model_training",
            "success",
            {
                "mode": "candidate_only" if candidate_only else "champion",
                "model_version": model_meta.get("model_version"),
                "model_sha256": model_meta.get("model_sha256"),
            },
        )
        if not candidate_only:
            _record_stage(
                cfg,
                "promotion",
                "success",
                {"promoted": True, "model_version": model_meta.get("model_version")},
            )
    else:
        print("NOT promoted: needs skill >= min_skill, enough folds won, and a 90% CI above 0.")
        _record_stage(cfg, "model_training", "success", {"mode": "rejected_candidate"})
        if not candidate_only:
            _record_stage(cfg, "promotion", "skipped", {"promoted": False})

    md_path = mon / "model_performance.md"
    md_path.write_text(T.generate_performance_report(report, model_meta), encoding="utf-8")

    if cfg.get("mlflow", {}).get("enabled"):
        run_id = T.log_mlflow(cfg, report, model_meta=model_meta, extra_artifacts=[md_path])
        if run_id:
            report["mlflow_run_id"] = run_id

    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def cmd_drift(cfg, args=None):
    from aeroai.monitoring.drift import drift_report

    X, _ = _load_xy(cfg)
    rep = drift_report(X)
    mon = resolve(cfg, "monitoring_dir")
    mon.mkdir(parents=True, exist_ok=True)
    (mon / "drift_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    _record_stage(
        cfg,
        "drift",
        "success",
        {"share_flagged": rep["share_flagged"], "drift_detected": rep["drift_detected"]},
    )
    print(
        json.dumps(
            {
                k: rep[k]
                for k in ("reference", "features_scored", "share_flagged", "drift_detected")
            },
            indent=2,
        )
    )
    print("most beyond noise:", rep["flagged_features"][:5])


def cmd_forecast(cfg, args=None):
    allow_stale = bool(getattr(args, "allow_stale", False))
    payload = generate_forecast(cfg, allow_live_weather=False)
    if payload["is_stale"] and not allow_stale:
        _record_stage(
            cfg,
            "forecast_generation",
            "failed",
            {"reason": f"stale data ({payload['data_age_days']} days old)"},
        )
        raise SystemExit(
            f"Refusing forecast: latest data is {payload['data_age_days']} days old "
            f"(limit {cfg['quality']['max_stale_days']}). Pass --allow-stale to generate an "
            f"offline/historical diagnostic forecast."
        )
    mon = resolve(cfg, "monitoring_dir")
    mon.mkdir(parents=True, exist_ok=True)
    (mon / "latest_forecast.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _record_stage(
        cfg,
        "forecast_generation",
        "success",
        {
            "forecast_for": payload["forecast_for"],
            "predicted_aqi": payload["predicted_aqi"],
            "model_version": payload["model_version"],
            "is_stale": payload["is_stale"],
        },
    )
    print(json.dumps(payload, indent=2))


def cmd_refresh(cfg, args=None):
    from aeroai.ingest.refresh import run_daily_refresh

    report = run_daily_refresh(
        cfg,
        cpcb_csv_url=getattr(args, "cpcb_url", None),
        enable_secondary=not bool(getattr(args, "no_secondary", False)),
        enable_backup=not bool(getattr(args, "no_backup", False)),
    )
    _record_stage(
        cfg,
        "refresh",
        "success" if report["primary_cpcb"]["status"] == "success" else "warning",
        {
            "primary_status": report["primary_cpcb"]["status"],
            "primary_age_days": report["primary_cpcb"].get("data_age_days"),
            "secondary_status": report["secondary_datagov"].get("status"),
            "backup_status": report["backup_openaq"].get("status"),
        },
    )
    print(json.dumps(report, indent=2))


COMMANDS = {
    "refresh": cmd_refresh,
    "ingest": cmd_ingest,
    "clean": cmd_clean,
    "weather": cmd_weather,
    "build": cmd_build,
    "train": cmd_train,
    "drift": cmd_drift,
    "forecast": cmd_forecast,
}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="aeroai")
    ap.add_argument("command", choices=COMMANDS)
    ap.add_argument("--config", default=None)
    ap.add_argument(
        "--cpcb-url",
        default=None,
        help="refresh only: optional CPCB 15-minute CSV URL to validate and stage.",
    )
    ap.add_argument(
        "--no-secondary",
        action="store_true",
        help="refresh only: skip data.gov.in secondary API check.",
    )
    ap.add_argument(
        "--no-backup",
        action="store_true",
        help="refresh only: skip OpenAQ backup source refresh.",
    )
    ap.add_argument(
        "--force-promote",
        action="store_true",
        help="train only: save the model even if the gate fails. For CI smoke tests "
        "on synthetic data; the model is marked unproven in its metadata.",
    )
    ap.add_argument(
        "--candidate-only",
        action="store_true",
        help="train: save a passing model under models/candidate, never champion.",
    )
    ap.add_argument(
        "--allow-stale",
        action="store_true",
        help="forecast only: emit diagnostic forecast even when data exceeds max_stale_days.",
    )
    args = ap.parse_args(argv)
    COMMANDS[args.command](load_config(args.config), args)


if __name__ == "__main__":
    sys.exit(main())
