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
