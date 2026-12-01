"""Three-tier daily data refresh with checksum manifests and fail-safe preservation.

Source hierarchy:
  1. Primary   : CPCB CCR original 15-minute CSVs in `data/raw/cpcb/` (official station records)
  2. Secondary : data.gov.in official CPCB AQI API (`AQI_API_KEY`), stored separately under
                 `data/raw/datagov/`
  3. Backup    : OpenAQ v3 (`OPENAQ_API_KEY`), stored separately under `data/raw/openaq/` and
                 `data/processed/openaq_hourly.parquet` with `is_official_cpcb=False`

Rules enforced:
  - Every downloaded or registered source file stores its SHA256 checksum and source timestamp.
  - Failed downloads NEVER delete or overwrite existing valid snapshots.
  - If primary CPCB data is older than `max_stale_days` (default 3), a clear stale warning is
    emitted; backup/secondary sources are never misrepresented as live primary CPCB readings.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import tempfile
from pathlib import Path

import pandas as pd
import requests

from aeroai.config import ROOT, resolve
from aeroai.forecast import resolve_optional
from aeroai.ingest.cpcb import load_cpcb_file, parse_timestamps
from aeroai.timeutil import assess_freshness, format_ist, now_ist, to_ist_aware, to_ist_naive

logger = logging.getLogger(__name__)

DATAGOV_URL = "https://api.data.gov.in/resource/3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69"
OPENAQ_BASE = "https://api.openaq.org/v3"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_json(dest: Path, payload: dict | list) -> str:
    raw = json.dumps(payload, indent=2, default=str).encode("utf-8")
    _atomic_write_bytes(dest, raw)
    return hashlib.sha256(raw).hexdigest()


def _load_existing_manifest(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def refresh_primary_cpcb(
    cfg: dict,
    *,
    cpcb_csv_url: str | None = None,
    incoming_dir: Path | None = None,
    timeout: int = 30,
) -> dict:
    """Register primary CPCB 15-min CSVs and validate any staged/downloaded file."""
    raw_dir = resolve(cfg, "raw_cpcb_dir")
    raw_dir.mkdir(parents=True, exist_ok=True)
    incoming = incoming_dir or resolve_optional(cfg, "incoming_cpcb_dir", "data/incoming/cpcb")
    url = (
        cpcb_csv_url
        or os.getenv("AEROAI_CPCB_CSV_URL")
        or cfg.get("refresh", {}).get("cpcb_csv_url")
    )

    actions: list[str] = []
    errors: list[str] = []

    if url:
        try:
            resp = requests.get(url, timeout=timeout)
            resp.raise_for_status()
            with tempfile.TemporaryDirectory() as tmp:
                cand = Path(tmp) / "Raw_Data_downloaded_site_5594_15M.csv"
                cand.write_bytes(resp.content)
                hourly = load_cpcb_file(cand, cfg["ingest"]["min_fraction"])
                if hourly.empty:
                    raise ValueError("Downloaded CSV produced zero valid hourly rows")
                year = pd.Timestamp(hourly.index.max()).year
                dest = raw_dir / f"Raw_Data_{year}_site_5594_doon_university_dehradun_ukpcb_15M.csv"
                _atomic_write_bytes(dest, resp.content)
                actions.append(f"downloaded_and_validated:{dest.name}")
        except (requests.RequestException, ValueError, OSError) as exc:
            errors.append(f"CPCB primary download failed (existing files preserved): {exc}")

    if incoming.exists() and incoming.is_dir():
        for cand in sorted(incoming.glob("*.csv")):
            try:
                hourly = load_cpcb_file(cand, cfg["ingest"]["min_fraction"])
                if hourly.empty:
                    raise ValueError("Empty hourly data")
                dest = raw_dir / cand.name
                with tempfile.NamedTemporaryFile(dir=raw_dir, delete=False) as tf:
                    tmp_dest = Path(tf.name)
                shutil.copy2(cand, tmp_dest)
                os.replace(tmp_dest, dest)
                actions.append(f"staged_from_incoming:{cand.name}")
            except (ValueError, OSError) as exc:
                errors.append(f"Incoming file {cand.name} rejected (existing preserved): {exc}")

    csv_files = sorted(
        p
        for p in raw_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".csv", ".xlsx", ".xls", ".parquet"}
    )
    entries = []
    latest_ts: pd.Timestamp | None = None
    for path in csv_files:
        try:
            hourly = (
                load_cpcb_file(path, cfg["ingest"]["min_fraction"])
                if path.suffix.lower() != ".parquet"
                else None
            )
            end_ts = (
                pd.Timestamp(hourly.index.max())
                if hourly is not None and not hourly.empty
                else None
            )
            start_ts = (
                pd.Timestamp(hourly.index.min())
                if hourly is not None and not hourly.empty
                else None
            )
            if end_ts is not None and (latest_ts is None or end_ts > latest_ts):
                latest_ts = end_ts
            entries.append(
                {
                    "file": str(path.relative_to(raw_dir)),
                    "sha256": sha256_file(path),
                    "bytes": path.stat().st_size,
                    "source_start_ist": format_ist(start_ts),
                    "source_end_ist": format_ist(end_ts),
                }
            )
        except Exception as exc:
            errors.append(f"Failed inspecting {path.name}: {exc}")

    max_stale = int(cfg.get("quality", {}).get("max_stale_days", 3))
    freshness = assess_freshness(latest_ts, latest_ts, max_stale_days=max_stale)
    status = (
        "success" if entries and not errors else ("preserved_with_errors" if entries else "failed")
    )
    return {
        "source_tier": "primary_cpcb_ccr",
        "is_official_cpcb": True,
        "status": status,
        "checked_at_ist": now_ist().isoformat(),
        "files_count": len(entries),
        "files": entries,
        "latest_source_timestamp_ist": freshness["latest_observation_ist"],
        "data_age_days": freshness["data_age_days"],
        "is_stale": freshness["is_stale"],
        "freshness_status": freshness["freshness_status"],
        "warnings": freshness["warnings"],
        "actions": actions,
        "errors": errors,
    }


def _rel_display(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def refresh_secondary_datagov(
    cfg: dict,
    *,
    api_key: str | None = None,
    timeout: int = 25,
) -> dict:
    """Fetch official CPCB AQI snapshot from data.gov.in; preserve prior snapshot on failure."""
    key = api_key if api_key is not None else os.getenv("AQI_API_KEY", "")
    dest = resolve_optional(cfg, "datagov_raw", "data/raw/datagov/datagov_site5594_latest.json")
    prior_exists = dest.is_file()
    prior_sha = sha256_file(dest) if prior_exists else None

    if not key:
        return {
            "source_tier": "secondary_datagov",
            "is_official_cpcb": True,
            "status": "skipped_no_api_key",
            "checked_at_ist": now_ist().isoformat(),
            "preserved_previous": prior_exists,
            "sha256": prior_sha,
            "path": _rel_display(dest) if prior_exists else None,
            "error": "AQI_API_KEY is not configured",
        }

    try:
        resp = requests.get(
            DATAGOV_URL,
            params={"api-key": key, "format": "json", "limit": 50, "filters[city]": "Dehradun"},
            timeout=timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        records = payload.get("records", [])
        station_records = [
            r
            for r in records
            if "doon" in str(r.get("station", "")).lower()
            or "5594" in str(r.get("station", "")).lower()
        ] or records
        if not station_records:
            raise ValueError("data.gov.in returned zero Dehradun records")

        timestamps = parse_timestamps([r.get("last_update", "") for r in station_records]).dropna()
        latest_src = pd.Timestamp(timestamps.max()) if not timestamps.empty else None
        out_doc = {
            "source_tier": "secondary_datagov",
            "is_official_cpcb": True,
            "fetched_at_ist": now_ist().isoformat(),
            "latest_source_timestamp_ist": format_ist(latest_src),
            "record_count": len(station_records),
            "records": station_records,
        }
        digest = _atomic_write_json(dest, out_doc)
        return {
            "source_tier": "secondary_datagov",
            "is_official_cpcb": True,
            "status": "success",
            "checked_at_ist": now_ist().isoformat(),
            "latest_source_timestamp_ist": format_ist(latest_src),
            "record_count": len(station_records),
            "sha256": digest,
            "path": _rel_display(dest),
            "preserved_previous": False,
        }
    except (requests.RequestException, ValueError, OSError) as exc:
        logger.warning("Secondary data.gov.in refresh failed: %s", exc)
        prior_ts = None
        if prior_exists:
            try:
                prior_ts = json.loads(dest.read_text(encoding="utf-8")).get(
                    "latest_source_timestamp_ist"
                )
            except (OSError, json.JSONDecodeError):
                prior_ts = None
        return {
            "source_tier": "secondary_datagov",
            "is_official_cpcb": True,
            "status": "failed_preserved_previous" if prior_exists else "failed",
            "checked_at_ist": now_ist().isoformat(),
            "latest_source_timestamp_ist": prior_ts,
            "preserved_previous": prior_exists,
            "sha256": prior_sha,
            "path": _rel_display(dest) if prior_exists else None,
            "error": str(exc),
        }


def _map_openaq_sensor(sensor: dict) -> tuple[str, float] | None:
    """Map an OpenAQ v3 sensor descriptor to (canonical_col, scale_factor)."""
    param = sensor.get("parameter", {})
    name = str(param.get("name", "")).lower()
    units = str(param.get("units", "")).lower()
    if name == "pm25":
        return ("PM2.5", 1.0)
    if name == "pm10":
        return ("PM10", 1.0)
    if name == "o3" and ("ug" in units or "µg" in units):
        return ("Ozone", 1.0)
    if name == "no2" and ("ug" in units or "µg" in units):
        return ("NO2", 1.0)
    if name == "so2" and ("ug" in units or "µg" in units):
        return ("SO2", 1.0)
    if name == "co" and ("ug" in units or "µg" in units):
        return ("CO", 0.001)  # OpenAQ CO mass is µg/m³ -> CPCB uses mg/m³
    if name == "temperature":
        return ("AT", 1.0)
    if name == "relativehumidity":
        return ("RH", 1.0)
    if name == "wind_speed":
        return ("WS", 1.0)
    return None


def refresh_backup_openaq(
    cfg: dict,
    *,
    api_key: str | None = None,
    location_id: int = 317035,
    lookback_days: int = 7,
    timeout: int = 20,
) -> dict:
    """Fetch OpenAQ backup hourly readings as a separate non-official source."""
    key = api_key if api_key is not None else os.getenv("OPENAQ_API_KEY", "")
    raw_dest = resolve_optional(
        cfg, "openaq_raw", f"data/raw/openaq/openaq_{location_id}_latest.json"
    )
    parquet_dest = resolve_optional(cfg, "openaq_hourly", "data/processed/openaq_hourly.parquet")
    prior_exists = raw_dest.is_file()
    prior_sha = sha256_file(raw_dest) if prior_exists else None

    if not key:
        return {
            "source_tier": "backup_openaq",
            "is_official_cpcb": False,
            "status": "skipped_no_api_key",
            "checked_at_ist": now_ist().isoformat(),
            "preserved_previous": prior_exists,
            "sha256": prior_sha,
            "path": _rel_display(raw_dest) if prior_exists else None,
            "error": "OPENAQ_API_KEY is not configured",
        }

    headers = {"X-API-Key": key}
    try:
        loc_resp = requests.get(
            f"{OPENAQ_BASE}/locations/{location_id}", headers=headers, timeout=timeout
        )
        loc_resp.raise_for_status()
        loc_results = loc_resp.json().get("results", [])
        if not loc_results:
            raise ValueError(f"OpenAQ location {location_id} not found")
        loc_info = loc_results[0]

        date_from = (
            (now_ist() - pd.Timedelta(days=lookback_days))
            .tz_convert("UTC")
            .strftime("%Y-%m-%dT%H:%M:%SZ")
        )

        # Prefer µg/m³ mass sensors for gases; map sensor_id -> (canonical_col, scale)
        selected_sensors: dict[int, tuple[str, float]] = {}
        seen_cols: set[str] = set()
        for sensor in loc_info.get("sensors", []):
            mapped = _map_openaq_sensor(sensor)
            if mapped and mapped[0] not in seen_cols:
                selected_sensors[int(sensor["id"])] = mapped
                seen_cols.add(mapped[0])

        series_by_col: dict[str, dict[pd.Timestamp, float]] = {}
        for sid, (col, scale) in selected_sensors.items():
            h_resp = requests.get(
                f"{OPENAQ_BASE}/sensors/{sid}/hours",
                params={"datetime_from": date_from, "limit": 500},
                headers=headers,
                timeout=timeout,
            )
            h_resp.raise_for_status()
            col_map: dict[pd.Timestamp, float] = {}
            for row in h_resp.json().get("results", []):
                dt_local = row.get("period", {}).get("datetimeTo", {}).get("local")
                dt_utc = row.get("period", {}).get("datetimeTo", {}).get("utc")
                val = row.get("value")
                if val is None:
                    continue
                ts = to_ist_naive(dt_local or dt_utc)
                if pd.notna(ts) and float(val) >= 0:
                    col_map[ts] = float(val) * scale
            if col_map:
                series_by_col[col] = col_map

        # Also query /latest so freshest point is captured in raw manifest
        latest_resp = requests.get(
            f"{OPENAQ_BASE}/locations/{location_id}/latest", headers=headers, timeout=timeout
        )
        latest_resp.raise_for_status()
        latest_rows = latest_resp.json().get("results", [])

        if not series_by_col and not latest_rows:
            raise ValueError("OpenAQ returned no hourly or latest measurements")

        df = pd.DataFrame(series_by_col).sort_index() if series_by_col else pd.DataFrame()
        if not df.empty:
            df.index.name = "timestamp"
            df["source"] = "openaq_backup"
            df["is_official_cpcb"] = False
            parquet_dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=parquet_dest.parent, delete=False) as tf:
                tmp_pq = Path(tf.name)
            df.to_parquet(tmp_pq)
            os.replace(tmp_pq, parquet_dest)

        latest_candidates = [
            to_ist_aware(r["datetime"].get("local") or r["datetime"].get("utc"))
            for r in latest_rows
            if isinstance(r.get("datetime"), dict)
        ]
        if not df.empty:
            latest_candidates.append(to_ist_aware(df.index.max()))
        latest_src = max(latest_candidates) if latest_candidates else None

        raw_doc = {
            "source_tier": "backup_openaq",
            "is_official_cpcb": False,
            "location_id": location_id,
            "location_name": loc_info.get("name"),
            "fetched_at_ist": now_ist().isoformat(),
            "latest_source_timestamp_ist": latest_src.isoformat()
            if latest_src is not None
            else None,
            "hourly_rows": int(len(df)),
            "sensors_selected": {str(k): v[0] for k, v in selected_sensors.items()},
            "latest": latest_rows,
        }
        digest = _atomic_write_json(raw_dest, raw_doc)
        return {
            "source_tier": "backup_openaq",
            "is_official_cpcb": False,
            "status": "success",
            "location_id": location_id,
            "checked_at_ist": now_ist().isoformat(),
            "latest_source_timestamp_ist": raw_doc["latest_source_timestamp_ist"],
            "hourly_rows": int(len(df)),
            "sha256": digest,
            "path": _rel_display(raw_dest),
            "parquet_path": _rel_display(parquet_dest) if not df.empty else None,
            "preserved_previous": False,
        }
    except (requests.RequestException, ValueError, OSError) as exc:
        logger.warning("Backup OpenAQ refresh failed: %s", exc)
        prior_ts = None
        if prior_exists:
            try:
                prior_ts = json.loads(raw_dest.read_text(encoding="utf-8")).get(
                    "latest_source_timestamp_ist"
                )
            except (OSError, json.JSONDecodeError):
                prior_ts = None
        return {
            "source_tier": "backup_openaq",
            "is_official_cpcb": False,
            "status": "failed_preserved_previous" if prior_exists else "failed",
            "location_id": location_id,
            "checked_at_ist": now_ist().isoformat(),
            "latest_source_timestamp_ist": prior_ts,
            "preserved_previous": prior_exists,
            "sha256": prior_sha,
            "path": _rel_display(raw_dest) if prior_exists else None,
            "error": str(exc),
        }


def run_daily_refresh(
    cfg: dict,
    *,
    cpcb_csv_url: str | None = None,
    enable_secondary: bool = True,
    enable_backup: bool = True,
) -> dict:
    """Execute Primary (CPCB CSV) -> Secondary (data.gov.in) -> Backup (OpenAQ) refresh."""
    mon = resolve(cfg, "monitoring_dir")
    mon.mkdir(parents=True, exist_ok=True)
    manifest_path = mon / "source_manifest.json"
    prior_manifest = _load_existing_manifest(manifest_path)

    r_cfg = cfg.get("refresh", {})
    primary = refresh_primary_cpcb(cfg, cpcb_csv_url=cpcb_csv_url)
    secondary = (
        refresh_secondary_datagov(cfg)
        if enable_secondary
        else {"source_tier": "secondary_datagov", "status": "disabled"}
    )
    backup = (
        refresh_backup_openaq(
            cfg,
            location_id=int(r_cfg.get("openaq_location_id", 317035)),
            lookback_days=int(r_cfg.get("openaq_lookback_days", 7)),
        )
        if enable_backup
        else {"source_tier": "backup_openaq", "status": "disabled"}
    )

    warnings: list[str] = list(primary.get("warnings", []))
    if primary.get("is_stale"):
        warnings.append(
            "Primary CPCB 15-minute CSV data exceeds max_stale_days; "
            "secondary/backup sources are kept separate and never shown as live CPCB readings."
        )

    report = {
        "timezone": "Asia/Kolkata",
        "refreshed_at_ist": now_ist().isoformat(),
        "primary_cpcb": primary,
        "secondary_datagov": secondary,
        "backup_openaq": backup,
        "primary_is_stale": bool(primary.get("is_stale", True)),
        "warnings": warnings,
    }
    manifest = {
        "timezone": "Asia/Kolkata",
        "updated_at_ist": now_ist().isoformat(),
        "previous_updated_at_ist": prior_manifest.get("updated_at_ist"),
        "sources": {
            "primary_cpcb_ccr": primary,
            "secondary_datagov": secondary,
            "backup_openaq": backup,
        },
    }
    _atomic_write_json(manifest_path, manifest)
    _atomic_write_json(mon / "refresh_report.json", report)
    return report
