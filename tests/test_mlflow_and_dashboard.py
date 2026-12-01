import json
import sys
from pathlib import Path

import pytest

from aeroai.train import generate_performance_report, log_mlflow


def test_generate_performance_report_includes_all_models():
    report = {
        "evaluated_at_ist": "2026-12-01T10:00:00+05:30",
        "dataset": "CPCB hourly -> daily",
        "target_definition": "AQI(t+1)",
        "forecast_horizon": "next_day",
        "train_start": "2022-04-23",
        "train_end": "2026-11-27",
        "eval_start": "2025-12-03",
        "eval_end": "2026-11-27",
        "n_folds": 4,
        "n_rows": 1147,
        "n_eval_rows": 243,
        "n_features": 70,
        "results": {
            "persistence": {
                "mae": 22.8,
                "rmse": 38.2,
                "r2": 0.54,
                "skill_vs_persistence": 0.0,
                "folds_won_pct": 0.0,
                "fold_rmse": [46.0],
            },
            "ridge": {
                "mae": 20.1,
                "rmse": 28.5,
                "r2": 0.74,
                "skill_vs_persistence": 0.25,
                "folds_won_pct": 0.75,
                "fold_rmse": [37.0],
            },
            "xgboost": {
                "mae": 19.9,
                "rmse": 28.9,
                "r2": 0.73,
                "skill_vs_persistence": 0.24,
                "folds_won_pct": 0.75,
                "fold_rmse": [36.9],
            },
        },
        "gate": {
            "skill": 0.24,
            "min_skill": 0.05,
            "folds_won_pct": 0.75,
            "min_folds_won_pct": 0.6,
            "skill_ci90": [0.08, 0.37],
            "promote": True,
        },
    }
    md = generate_performance_report(report, {"model_version": "v2-test", "model_sha256": "abc123"})
    assert "persistence" in md and "ridge" in md and "xgboost" in md
    assert "v2-test" in md


def test_log_mlflow_skips_gracefully_if_mlflow_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "mlflow", None)
    cfg = {"mlflow": {"enabled": True, "experiment": "test"}, "training": {"seed": 42}}
    run_id = log_mlflow(
        cfg,
        {
            "n_folds": 1,
            "n_rows": 10,
            "results": {},
            "gate": {
                "promote": False,
                "min_skill": 0.05,
                "min_folds_won_pct": 0.6,
                "skill": 0.0,
                "folds_won_pct": 0.0,
                "skill_ci90": [0.0, 0.0],
            },
        },
    )
    assert run_id is None


def test_streamlit_dashboard_smoke_renders_with_missing_services(tmp_path, monkeypatch):
    st_testing = pytest.importorskip("streamlit.testing.v1")
    import pandas as pd
    import yaml

    from aeroai.aqi import daily_aqi, hourly_derived_aqi

    idx = pd.date_range("2026-11-20 00:00", periods=48, freq="h")
    hourly = pd.DataFrame(
        {"PM2.5": 45.0, "PM10": 75.0, "NO2": 20.0, "CO": 0.6, "Ozone": 35.0}, index=idx
    )
    daily = daily_aqi(hourly)
    ha = hourly_derived_aqi(hourly)

    proc = tmp_path / "data" / "processed"
    mon = tmp_path / "data" / "monitoring"
    m_dir = tmp_path / "models" / "champion"
    proc.mkdir(parents=True)
    mon.mkdir(parents=True)
    m_dir.mkdir(parents=True)
    hourly.to_parquet(proc / "hourly.parquet")
    daily.to_parquet(proc / "daily.parquet")
    ha.to_parquet(proc / "hourly_aqi.parquet")
    (mon / "quality_report.json").write_text(
        json.dumps({"ok": True, "rows": 48, "missing_hour_slots": 0, "solar_peak_hour": 12})
    )

    cfg = {
        "station": {"id": "site_5594", "lat": 30.2694, "lon": 78.0442, "name": "Doon"},
        "quality": {"max_stale_days": 3, "cleaning": {"enabled": False}},
        "mlflow": {"enabled": False},
        "paths": {
            "hourly": str(proc / "hourly.parquet"),
            "hourly_clean": str(proc / "hourly_clean.parquet"),
            "hourly_aqi": str(proc / "hourly_aqi.parquet"),
            "daily": str(proc / "daily.parquet"),
            "model_dir": str(m_dir),
            "monitoring_dir": str(mon),
        },
    }
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv("AEROAI_CONFIG", str(cfg_path))
    monkeypatch.setenv("AEROAI_API_URL", "http://127.0.0.1:59999")

    app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    at = st_testing.AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    assert not at.exception
    assert any("AeroAI" in t.value for t in at.title)
