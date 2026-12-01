import pandas as pd
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from aeroai.serve.api import app  # noqa: E402

client = TestClient(app)


def test_health_open():
    assert client.get("/health").json() == {"status": "ok"}


def test_forecast_requires_key(monkeypatch):
    monkeypatch.setenv("AEROAI_API_KEY", "secret")
    assert client.get("/forecast").status_code == 401
    assert client.get("/forecast", headers={"X-API-Key": "wrong"}).status_code == 401


def test_forecast_fails_closed_without_configured_key(monkeypatch):
    monkeypatch.delenv("AEROAI_API_KEY", raising=False)
    monkeypatch.delenv("AEROAI_ENV", raising=False)
    assert client.get("/forecast").status_code == 503


def test_metrics_exposed():
    assert client.get("/metrics/").status_code == 200


def test_ready_fails_closed_without_verified_champion(monkeypatch):
    import aeroai.serve.api as api

    monkeypatch.setattr(api, "_load", lambda: (_ for _ in ()).throw(ValueError("bad checksum")))
    response = client.get("/ready")
    assert response.status_code == 503
    assert "not ready" in response.json()["detail"]


def test_load_rejects_champion_checksum_mismatch(tmp_path, monkeypatch):
    import json
    from pathlib import Path

    import pytest

    import aeroai.serve.api as api

    model_dir = tmp_path / "champion"
    model_dir.mkdir()
    (model_dir / "model.json").write_text("not-a-model", encoding="utf-8")
    (model_dir / "metadata.json").write_text(
        json.dumps({"model_sha256": "0" * 64, "features": ["AQI"]}),
        encoding="utf-8",
    )
    cfg = {"paths": {"model_dir": str(model_dir)}}
    monkeypatch.setattr(api, "load_config", lambda: cfg)
    monkeypatch.setattr(api, "resolve", lambda _cfg, key: Path(_cfg["paths"][key]))

    with pytest.raises(ValueError, match="SHA256 verification failed"):
        api._load()


def _setup_api_fixture(tmp_path, monkeypatch, end_date: str):
    import hashlib
    import json

    import pandas as pd
    import yaml
    from xgboost import XGBRegressor

    import aeroai.serve.api as api
    from aeroai.aqi import daily_aqi, hourly_derived_aqi
    from aeroai.features import build_features

    start = pd.Timestamp(end_date) - pd.Timedelta(days=20)
    idx = pd.date_range(start, pd.Timestamp(end_date) + pd.Timedelta(hours=23), freq="h")
    hourly = pd.DataFrame(
        {
            "PM2.5": 55.0,
            "PM10": 90.0,
            "NO2": 25.0,
            "SO2": 8.0,
            "CO": 0.7,
            "Ozone": 35.0,
        },
        index=idx,
    )
    daily = daily_aqi(hourly)
    ha = hourly_derived_aqi(hourly)
    X, y = build_features(daily, [1, 2], [3], [], hourly=hourly, hourly_aqi=ha)
    lab = y.notna() & X["AQI"].notna()

    model = XGBRegressor(n_estimators=5, max_depth=2, random_state=42)
    model.fit(X.loc[lab], y.loc[lab])

    proc = tmp_path / "data" / "processed"
    mon = tmp_path / "data" / "monitoring"
    model_dir = tmp_path / "models" / "champion"
    proc.mkdir(parents=True)
    mon.mkdir(parents=True)
    model_dir.mkdir(parents=True)

    hourly.to_parquet(proc / "hourly.parquet")
    ha.to_parquet(proc / "hourly_aqi.parquet")
    daily.to_parquet(proc / "daily.parquet")
    model.save_model(model_dir / "model.json")
    sha = hashlib.sha256((model_dir / "model.json").read_bytes()).hexdigest()
    (model_dir / "metadata.json").write_text(
        json.dumps(
            {
                "model_name": "xgboost",
                "model_version": f"v2-{end_date}-{sha[:8]}",
                "trained_at": "2026-12-01T09:00:00+05:30",
                "data_end": end_date,
                "features": list(X.columns),
                "model_sha256": sha,
                "gate": {"promote": True},
            }
        ),
        encoding="utf-8",
    )

    cfg = {
        "station": {"id": "site_5594", "lat": 30.2694, "lon": 78.0442, "name": "Doon"},
        "features": {"lags": [1, 2], "roll_windows": [3], "diwali_dates": []},
        "forecast_weather": {"enabled": False},
        "quality": {
            "max_stale_days": 3,
            "min_hours_24h": 16,
            "min_hours_8h": 6,
            "min_pollutants": 3,
            "cleaning": {"enabled": False},
        },
        "paths": {
            "hourly": str(proc / "hourly.parquet"),
            "hourly_clean": str(proc / "hourly_clean.parquet"),
            "hourly_aqi": str(proc / "hourly_aqi.parquet"),
            "daily": str(proc / "daily.parquet"),
            "weather_raw": str(tmp_path / "missing_wx.parquet"),
            "forecast_raw": str(tmp_path / "missing_fc.parquet"),
            "model_dir": str(model_dir),
            "monitoring_dir": str(mon),
        },
    }
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setenv("AEROAI_CONFIG", str(cfg_path))
    monkeypatch.setenv("AEROAI_API_KEY", "test-key")
    monkeypatch.setattr(api, "load_config", lambda: cfg)
    return cfg


def test_ready_and_forecast_succeed_with_fresh_data(tmp_path, monkeypatch):
    from aeroai.timeutil import now_ist

    today_str = str(now_ist().date() - pd.Timedelta(days=1))
    expected_target = str(now_ist().date())
    _setup_api_fixture(tmp_path, monkeypatch, today_str)

    r_ready = client.get("/ready")
    assert r_ready.status_code == 200
    assert r_ready.json()["status"] == "ready"
    assert r_ready.json()["model_sha256_verified"] is True

    r_fc = client.get("/forecast", headers={"X-API-Key": "test-key"})
    assert r_fc.status_code == 200
    body = r_fc.json()
    assert body["forecast_for"] == expected_target
    assert body["based_on_data_through"] == today_str
    assert body["prediction_type"] == "model_estimate"
    assert body["is_official_cpcb_forecast"] is False
    assert isinstance(body["predicted_aqi"], float)


def test_forecast_and_ready_block_stale_data(tmp_path, monkeypatch):
    _setup_api_fixture(tmp_path, monkeypatch, "2024-01-15")
    assert client.get("/ready").status_code == 503
    r_fc = client.get("/forecast", headers={"X-API-Key": "test-key"})
    assert r_fc.status_code == 503
    assert "old" in r_fc.json()["detail"]


def test_forecast_rejects_future_timestamps(tmp_path, monkeypatch):
    from aeroai.timeutil import now_ist

    future_str = str((now_ist() + pd.Timedelta(days=5)).date())
    _setup_api_fixture(tmp_path, monkeypatch, future_str)
    r_fc = client.get("/forecast", headers={"X-API-Key": "test-key"})
    assert r_fc.status_code == 422
    assert "future" in r_fc.json()["detail"].lower()


def test_status_endpoint_is_open_and_safe(tmp_path, monkeypatch):
    from aeroai.timeutil import now_ist

    today_str = str(now_ist().date() - pd.Timedelta(days=1))
    _setup_api_fixture(tmp_path, monkeypatch, today_str)
    r = client.get("/status")
    assert r.status_code == 200
    assert r.json()["timezone"] == "Asia/Kolkata"
    assert "test-key" not in r.text
