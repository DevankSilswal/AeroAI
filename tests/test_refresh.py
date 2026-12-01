import hashlib
import json

import pandas as pd
import requests

import aeroai.ingest.refresh as R


def _make_cfg(tmp_path):
    raw_cpcb = tmp_path / "data" / "raw" / "cpcb"
    raw_cpcb.mkdir(parents=True)
    mon = tmp_path / "data" / "monitoring"
    mon.mkdir(parents=True)
    return {
        "ingest": {"min_fraction": 0.75},
        "quality": {"max_stale_days": 3},
        "refresh": {"openaq_location_id": 317035, "openaq_lookback_days": 7},
        "paths": {
            "raw_cpcb_dir": str(raw_cpcb),
            "incoming_cpcb_dir": str(tmp_path / "data" / "incoming" / "cpcb"),
            "datagov_raw": str(tmp_path / "data" / "raw" / "datagov" / "latest.json"),
            "openaq_raw": str(tmp_path / "data" / "raw" / "openaq" / "latest.json"),
            "openaq_hourly": str(tmp_path / "data" / "processed" / "openaq_hourly.parquet"),
            "monitoring_dir": str(mon),
        },
    }


def _write_cpcb_csv(path, start="2026-11-20 00:00", hours=8):
    rows = ["Timestamp,PM2.5 (µg/m³),PM10 (µg/m³)"]
    for t in pd.date_range(start, periods=hours * 4, freq="15min"):
        rows.append(f"{t:%Y-%m-%d %H:%M:%S},45.0,80.0")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_primary_cpcb_preserves_valid_data_when_download_fails(tmp_path, monkeypatch):
    cfg = _make_cfg(tmp_path)
    existing = tmp_path / "data" / "raw" / "cpcb" / "Raw_Data_2026_site_5594_15M.csv"
    _write_cpcb_csv(existing, "2026-11-20 00:00", hours=4)
    old_sha = hashlib.sha256(existing.read_bytes()).hexdigest()

    def failing_get(*args, **kwargs):
        raise requests.Timeout("CPCB unreachable")

    monkeypatch.setattr(R.requests, "get", failing_get)
    res = R.refresh_primary_cpcb(cfg, cpcb_csv_url="https://example.invalid/cpcb.csv")
    assert res["status"] == "preserved_with_errors"
    assert res["files_count"] == 1
    assert res["files"][0]["sha256"] == old_sha
    assert res["is_stale"] is True
    assert any("stale" in w.lower() for w in res["warnings"])


def test_secondary_datagov_saves_checksum_and_preserves_on_failure(tmp_path, monkeypatch):
    cfg = _make_cfg(tmp_path)

    class _Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "records": [
                    {
                        "station": "Doon University, Dehradun - UKPCB",
                        "last_update": "01-12-2026 09:00:00",
                        "pollutant_id": "PM2.5",
                        "avg_value": "58",
                    }
                ]
            }

    monkeypatch.setattr(R.requests, "get", lambda *a, **k: _Resp())
    ok = R.refresh_secondary_datagov(cfg, api_key="dummy-key")
    assert ok["status"] == "success"
    assert ok["is_official_cpcb"] is True
    assert len(ok["sha256"]) == 64
    assert "2026-12-01T09:00:00+05:30" == ok["latest_source_timestamp_ist"]

    def failing_get(*a, **k):
        raise requests.Timeout("data.gov.in timeout")

    monkeypatch.setattr(R.requests, "get", failing_get)
    fail = R.refresh_secondary_datagov(cfg, api_key="dummy-key")
    assert fail["status"] == "failed_preserved_previous"
    assert fail["preserved_previous"] is True
    assert fail["sha256"] == ok["sha256"]


def test_backup_openaq_stays_separate_and_preserves_on_failure(tmp_path, monkeypatch):
    cfg = _make_cfg(tmp_path)
    _write_cpcb_csv(
        tmp_path / "data" / "raw" / "cpcb" / "Raw_Data_2026_site_5594_15M.csv",
        "2026-11-20 00:00",
        hours=4,
    )

    class _FakeResp:
        def __init__(self, payload):
            self._p = payload

        def raise_for_status(self):
            pass

        def json(self):
            return self._p

    def fake_get(url, **kwargs):
        if url.endswith("/locations/317035"):
            return _FakeResp(
                {
                    "results": [
                        {
                            "name": "Doon University, Dehradun - UKPCB",
                            "sensors": [
                                {"id": 1, "parameter": {"name": "pm25", "units": "µg/m³"}},
                                {"id": 2, "parameter": {"name": "co", "units": "µg/m³"}},
                            ],
                        }
                    ]
                }
            )
        if "/sensors/1/hours" in url:
            return _FakeResp(
                {
                    "results": [
                        {
                            "value": 52.0,
                            "period": {"datetimeTo": {"local": "2026-12-01T08:00:00+05:30"}},
                        }
                    ]
                }
            )
        if "/sensors/2/hours" in url:
            return _FakeResp(
                {
                    "results": [
                        {
                            "value": 750.0,
                            "period": {"datetimeTo": {"local": "2026-12-01T08:00:00+05:30"}},
                        }
                    ]
                }
            )
        if url.endswith("/latest"):
            return _FakeResp(
                {
                    "results": [
                        {
                            "value": 52.0,
                            "datetime": {"local": "2026-12-01T08:30:00+05:30"},
                            "sensorsId": 1,
                        }
                    ]
                }
            )
        raise AssertionError(f"Unexpected URL {url}")

    monkeypatch.setenv("OPENAQ_API_KEY", "dummy-oaq")
    monkeypatch.delenv("AQI_API_KEY", raising=False)
    monkeypatch.setattr(R.requests, "get", fake_get)

    report = R.run_daily_refresh(cfg)
    assert report["backup_openaq"]["status"] == "success"
    assert report["backup_openaq"]["is_official_cpcb"] is False
    # Primary CPCB remains stale even when OpenAQ backup is live
    assert report["primary_is_stale"] is True
    assert any("stale" in w.lower() for w in report["warnings"])

    pq = pd.read_parquet(cfg["paths"]["openaq_hourly"])
    assert pq["CO"].iloc[0] == 0.75  # µg/m³ converted to mg/m³
    assert (pq["is_official_cpcb"] == False).all()  # noqa: E712

    manifest = json.loads(
        (tmp_path / "data" / "monitoring" / "source_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["sources"]["backup_openaq"]["sha256"] == report["backup_openaq"]["sha256"]

    # Subsequent failure preserves existing OpenAQ snapshot
    monkeypatch.setattr(
        R.requests, "get", lambda *a, **k: (_ for _ in ()).throw(requests.Timeout("down"))
    )
    fail = R.refresh_backup_openaq(cfg)
    assert fail["status"] == "failed_preserved_previous"
    assert fail["preserved_previous"] is True
    assert fail["sha256"] == report["backup_openaq"]["sha256"]
