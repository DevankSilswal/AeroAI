"""aeroai CLI: ingest -> weather -> build -> train -> drift."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from aeroai.aqi import daily_aqi
from aeroai.config import load_config, resolve
from aeroai.features import build_features, daily_weather
from aeroai.validate import validate_hourly


def cmd_ingest(cfg, args=None):
    from aeroai.ingest.cpcb import load_cpcb_dir

    hourly = load_cpcb_dir(resolve(cfg, "raw_cpcb_dir"), cfg["ingest"]["min_fraction"])
    report = validate_hourly(hourly, cfg["quality"]["max_missing_pct"])
    age = int((pd.Timestamp.now().normalize() - hourly.index.max().normalize()).days)
    report["data_age_days"] = age
    if age > cfg["quality"]["max_stale_days"]:
        report["warnings"].append(f"newest reading is {age} days old")
    out = resolve(cfg, "hourly")
    out.parent.mkdir(parents=True, exist_ok=True)
    hourly.to_parquet(out)
    mon = resolve(cfg, "monitoring_dir")
    mon.mkdir(parents=True, exist_ok=True)
    (mon / "quality_report.json").write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            {
                k: report[k]
                for k in ("rows", "start", "end", "data_age_days", "solar_peak_hour", "warnings")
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


def cmd_clean(cfg, args=None):
    from aeroai.clean import clean_hourly

    hourly = pd.read_parquet(resolve(cfg, "hourly"))
    cleaned, report = clean_hourly(hourly, cfg)
    cleaned.to_parquet(resolve(cfg, "hourly_clean"))
    mon = resolve(cfg, "monitoring_dir")
    mon.mkdir(parents=True, exist_ok=True)
    (mon / "cleaning_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def cmd_build(cfg, args=None):
    q = cfg["quality"]
    path = resolve(cfg, "hourly_clean") if q["cleaning"]["enabled"] else resolve(cfg, "hourly")
    if q["cleaning"]["enabled"] and not path.exists():
        raise SystemExit(
            "quality.cleaning.enabled is true but hourly_clean.parquet does not "
            "exist yet; run `aeroai clean` first"
        )
    hourly = pd.read_parquet(path)
    daily = daily_aqi(hourly, q["min_hours_24h"], q["min_hours_8h"], q["min_pollutants"])
    daily.to_parquet(resolve(cfg, "daily"))
    src = "cleaned" if q["cleaning"]["enabled"] else "raw"
    print(
        f"daily rows: {len(daily)}, valid AQI days: {int(daily['AQI'].notna().sum())} "
        f"(source: {src} hourly)"
    )


def _load_xy(cfg):
    daily = pd.read_parquet(resolve(cfg, "daily"))
    wx_path = resolve(cfg, "weather_raw")
    wx = daily_weather(pd.read_parquet(wx_path)) if wx_path.exists() else None
    fc = None
    fc_path = resolve(cfg, "forecast_raw")
    if cfg.get("forecast_weather", {}).get("enabled") and fc_path.exists():
        fc = daily_weather(pd.read_parquet(fc_path), prefix="fc_")
    f = cfg["features"]
    return build_features(daily, f["lags"], f["roll_windows"], f["diwali_dates"], wx, fc)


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
    (mon / "training_report.json").write_text(json.dumps(report, indent=2))
    for n, r in report["results"].items():
        print(
            f"{n:12s} RMSE={r['rmse']:7.2f} MAE={r['mae']:7.2f} "
            f"skill={r['skill_vs_persistence']:+.3f} folds={r['fold_rmse']}"
        )
    print("gate:", report["gate"])
    if cfg["mlflow"]["enabled"]:
        T.log_mlflow(cfg, report)
    forced = bool(getattr(args, "force_promote", False))
    candidate_only = bool(getattr(args, "candidate_only", False))
    model_dir = resolve(cfg, "model_dir")

    if candidate_only:
        import shutil

        model_dir = Path("models/candidate")
        shutil.rmtree(model_dir, ignore_errors=True)

    if report["gate"]["promote"] or forced:
        if forced and not report["gate"]["promote"]:
            report["gate"]["forced"] = True
            print("WARNING: --force-promote used although the gate failed (CI smoke test only).")
        p = T.fit_and_save_champion(X, y, cfg, report, model_dir, str(X.index.max().date()))
        print("CANDIDATE READY ->" if candidate_only else "PROMOTED ->", p)
    else:
        print("NOT promoted: needs skill >= min_skill, enough folds won, and a 90% CI above 0.")


def cmd_drift(cfg, args=None):
    from aeroai.monitoring.drift import drift_report

    X, _ = _load_xy(cfg)
    rep = drift_report(X)
    mon = resolve(cfg, "monitoring_dir")
    mon.mkdir(parents=True, exist_ok=True)
    (mon / "drift_report.json").write_text(json.dumps(rep, indent=2))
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


COMMANDS = {
    "ingest": cmd_ingest,
    "clean": cmd_clean,
    "weather": cmd_weather,
    "build": cmd_build,
    "train": cmd_train,
    "drift": cmd_drift,
}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="aeroai")
    ap.add_argument("command", choices=COMMANDS)
    ap.add_argument("--config", default=None)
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
    args = ap.parse_args(argv)
    COMMANDS[args.command](load_config(args.config), args)


if __name__ == "__main__":
    sys.exit(main())
