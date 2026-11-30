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
