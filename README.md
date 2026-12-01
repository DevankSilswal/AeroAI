# AeroAI v2 — Dehradun Air Quality Monitoring & Forecasting System

AeroAI is an end-to-end air quality monitoring and **next-day AQI forecasting** platform for **Doon University, Dehradun — UKPCB (`site_5594`)**, built on multi-year CPCB 15-minute/hourly observations with strict `Asia/Kolkata` (IST) time handling, CPCB-compliant AQI calculation, zero-leakage hourly feature engineering, chronological walk-forward validation, a statistical + SHA256 champion promotion gate, FastAPI serving, Streamlit visualization, MLflow experiment tracking, Prometheus/Grafana monitoring, and GitHub Actions CI/CD.

---

## 1. Problem Statement & Forecasting Design

Dehradun experiences strong seasonal and diurnal air quality swings (monsoon washout vs post-monsoon/winter PM accumulation and spring ozone). Early prototypes failed because they trained on single-year daily data without lag or intraday signals and could not beat a naive `tomorrow = today` persistence baseline.

AeroAI v2 resolves this with an **hourly-to-daily forecasting architecture**:
- **Data resolution:** Raw 15-minute CPCB readings are validated and aggregated into **hourly IST observations** (`hourly.parquet` → `hourly_clean.parquet`).
- **Forecast target & horizon:** **Next-day (+1 calendar day / 24h) official CPCB-method daily AQI** (`AQI(t+1)`), predicted from observations available through the end of day `t` (`23:00 IST`).
- **Important distinction:**
  - **Hourly pollutant concentrations** are station observations.
  - **`hourly_derived_aqi`** (`data/processed/hourly_aqi.parquet`) is a causal 24h/8h rolling hourly **estimate/indicator** (`is_official_cpcb_aqi = False`), **not** an official CPCB published AQI.
  - **Daily `AQI`** (`data/processed/daily.parquet`) follows CPCB daily averaging and minimum-coverage rules.
  - **Forecast outputs** are explicitly labelled `prediction_type = "model_estimate"` (`is_official_cpcb_forecast = False`), **never** official CPCB forecasts.
  - AeroAI forecasts a **single next-day daily AQI value**, not synthetic 24-hour hourly steps.

---

## 2. Monitoring Station & Data Source

- **Station:** Doon University, Dehradun — UKPCB (`site_5594`)
- **Coordinates:** `30.2694° N, 78.0442° E`
- **Primary Source:** CPCB CCR Data Repository (`Raw_Data_<year>_site_5594_doon_university_dehradun_ukpcb_15M.csv`, 2022–2026)
- **Observed CPCB Coverage (current snapshot):** `2022-04-22 16:00:00` to `2026-11-28 23:00:00` IST (`166,464` raw 15-minute rows → `36,888` hourly rows; `313` hours dropped under the 75% completeness rule; `1,682` calendar days; `1,293` valid CPCB-method AQI days; `1,147` labelled model-ready days).
- **Optional Weather Context:** Open-Meteo ERA5 reanalysis (`weather_hourly.parquet`, `Asia/Kolkata`) aggregated per day `t` (`wx_*`), plus Open-Meteo Previous Runs day-ahead weather forecasts (`forecast_weather.enabled: true`, `forecast_prev1.parquet` / live forecast at inference).
- **3-Tier Daily Data Refresh (`aeroai refresh`):**
  1. **Primary:** CPCB CCR 15-minute CSVs (`data/raw/cpcb/`), validated with SHA256 checksums and IST source timestamps (`data/monitoring/source_manifest.json`).
  2. **Secondary:** `data.gov.in` official CPCB AQI API (`AQI_API_KEY`), stored separately under `data/raw/datagov/`.
  3. **Backup:** OpenAQ v3 (`OPENAQ_API_KEY`, location `317035`), stored separately under `data/raw/openaq/` and `data/processed/openaq_hourly.parquet` (`is_official_cpcb=False`).
  - Failed downloads preserve prior valid snapshots, and primary data older than `3` days always triggers a stale warning without faking live readings.

---

## 3. Architecture & Pipeline Stages

```text
CPCB Raw 15-min CSV/Parquet (data/raw/cpcb/)
  └─▶ Hourly Ingestion (75% rule, vector WD, IST wall-clock) ──▶ data/processed/hourly.parquet + ingest_report.json
        └─▶ Validation (duplicates, ranges, solar-peak ~12:00 IST, future/staleness check) ──▶ quality_report.json
              └─▶ Sensor Cleaning (out-of-range, BP/WS flatlines, PM10 saturation -> NaN) ──▶ hourly_clean.parquet + cleaning_report.json
                    ├─▶ Hourly Rolling AQI Indicator (non-official) ──▶ data/processed/hourly_aqi.parquet
                    ├─▶ Daily CPCB AQI (24h/8h rules, >=3 pollutants incl. PM) ──▶ data/processed/daily.parquet
                    └─▶ Causal Feature Engineering (daily lags/rolls + hourly intraday <= 23:00 + weather + calendar)
                          └─▶ features.parquet + model_ready.parquet
                                └─▶ Expanding-Window Walk-Forward CV (4 folds × 90 days)
                                      ├─▶ MLflow Tracking + model_performance.md + training_report.json
                                      └─▶ Promotion Gate (skill >= 5%, folds >= 60%, 90% CI > 0, SHA256)
                                            └─▶ models/champion/{model.json,metadata.json}
                                                  ├─▶ FastAPI (/health, /ready, /forecast, /status, /metrics/)
                                                  ├─▶ Streamlit Dashboard (6 tabs, IST clock & freshness aware)
                                                  └─▶ Prometheus + Grafana Alerts
```

---

## 4. AQI Calculation Methodology (`src/aeroai/aqi.py`)

Implemented directly from the CPCB National Air Quality Index specification:
- **24-hour pollutants (`PM2.5`, `PM10`, `NO2`, `SO2`, `NH3`):** Daily arithmetic mean, requiring `>= 16` valid hours (`quality.min_hours_24h`).
- **8-hour pollutants (`CO` in `mg/m³`, `Ozone` in `µg/m³`):** Daily maximum of causal 8-hour rolling means (`min_periods = 6`), additionally requiring `>= 6` valid hours on that calendar day so missing days cannot inherit the previous evening's rolling window.
- **Aggregation rule:** `AQI = max(sub_indices)`, computed only when `>= 3` pollutant sub-indices are valid and at least one of `PM2.5` or `PM10` is present.
- **Boundary handling:** Negative/NaN concentrations return `NaN`; piecewise linear interpolation follows CPCB breakpoints and caps above the severe upper edge at `500`.

---

## 5. Feature Engineering & Leakage Prevention (`src/aeroai/features.py`)

Each training row is indexed by day `t` and predicts `AQI(t+1)`:
- **Daily pollutant & AQI signals (`<= day t`):** Current-day concentrations, `AQI`, `AQI_change_1d`, lags (`1, 2, 3, 7` days), rolling means and standard deviations (`3, 7, 14` days).
- **Causal hourly intraday features (`00:00..23:00` of day `t`):**
  - `PM2.5` / `PM10`: `last_3h` (21:00–23:00), `last_6h` (18:00–23:00), `daytime_mean` (10:00–16:00), `evening_delta` (`last_6h - daytime_mean`), `hourly_std`, `valid_hours`.
  - `Ozone` / `NO2` / `CO`: `last_6h` (18:00–23:00), `hourly_max`.
  - `hourly_aqi_last` and `hourly_aqi_max` from causal trailing `hourly_derived_aqi`.
- **Weather (`<= day t`):** Daily Open-Meteo `wx_*` temperature, humidity, precipitation, wind speed, surface pressure, cloud cover.
- **Target-day deterministic calendar/event features (`day t+1`):** `doy_sin`, `doy_cos`, `dow`, `is_weekend`, `days_to_diwali`, `diwali_window`, `stubble_season`, `winter`.
- **Automated leakage tests:** `tests/test_features.py` verifies that mutating observations at `t+1 00:00` or later leaves every feature in row `t` bit-for-bit identical.

---

## 6. Model Evaluation, Measured Results & Promotion Gate (`src/aeroai/train.py`)

### Evaluation Methodology
- **Validation:** Chronological expanding-window walk-forward CV with **4 folds × 90 calendar days** (`eval_start: 2025-12-03` → `eval_end: 2026-11-27`, `243` out-of-sample days, `min_train_days: 365`). No random shuffling.
- **Hyperparameter tuning:** Inside each training fold only, 12 XGBoost configurations are evaluated on two strictly chronological inner splits (`65%→80%`, `80%→100%`).
- **Baselines compared on identical folds:** Persistence (`AQI(t+1) = AQI(t)`), Monthly Climatology, Ridge Regression, XGBoost (direct), and `xgb_subindex` (per-pollutant sub-index max).

### Actual Measured Walk-Forward Results (`77` features, `1,147` labelled days)

| Model | MAE | RMSE | R² | Skill vs Persistence | Folds Won | Fold RMSEs |
|---|---:|---:|---:|---:|---:|---|
| `persistence` | 22.79 | 38.17 | 0.542 | +0.0% | 0% | `[46.182, 21.157, 21.783, 44.806]` |
| `climatology` | 37.47 | 52.04 | 0.149 | -36.3% | 0% | `[56.406, 67.772, 27.180, 51.060]` |
| `ridge` | 19.72 | 28.48 | 0.745 | +25.4% | 75% | `[36.800, 26.551, 18.433, 26.759]` |
| **`xgboost`** | **19.75** | **28.52** | **0.744** | **+25.3%** | **75%** | **`[35.755, 26.882, 20.270, 27.054]`** |
| `xgb_subindex` | 19.32 | 28.52 | 0.744 | +25.3% | 75% | `[36.479, 28.399, 19.082, 26.023]` |

- **Honest comparison:** Adding causal intraday hourly features + Open-Meteo day-ahead weather improved XGBoost RMSE from `31.48` → `28.52` (+25.3% skill vs persistence; MAE `19.75`, R² `0.744`), nearly matching the linear `ridge` baseline (`28.48`). Both strongly outperform persistence overall while trailing persistence in low-variance pre-monsoon fold 2 (`26.88` vs `21.16`).
- **Promotion gate (`configs/config.yaml`):** Requires `skill >= 0.05`, `folds_won_pct >= 0.60`, and `90% calendar-contiguous block-bootstrap CI lower bound > 0`.
  - **Measured gate outcome:** `skill = +0.2527`, `folds_won_pct = 0.75`, `90% CI = [0.0999, 0.3806]` → **`promote = True`**.
  - **Active Champion:** `v2-2026-11-28-98b911f9` (native XGBoost JSON, SHA256 verified before every inference/promotion).

---

## 7. Date & Time Logic (`src/aeroai/timeutil.py`)

- All runtime clocks and freshness checks use `ZoneInfo("Asia/Kolkata")`.
- The system explicitly separates:
  1. Current IST date/time (`now_ist()`).
  2. Latest CPCB observation timestamp (`latest_observation_ist`).
  3. Latest complete hourly observation with valid PM (`latest_complete_hour_ist`).
  4. Data age (`data_age_days`, `data_age_hours`) and status (`current` / `incomplete` / `stale` / `future_invalid`).
- Future timestamps in CPCB inputs or API inference are rejected (`DataQualityError` / HTTP `422`).
- Stale datasets (`data_age_days > quality.max_stale_days`, default `3`) block `/ready` and `/forecast` with HTTP `503`.

---

## 8. FastAPI Backend (`src/aeroai/serve/api.py`)

- `GET /health` — Process liveness check (`{"status": "ok"}`).
- `GET /ready` — Readiness probe verifying champion SHA256, readable datasets, non-future timestamps, and IST freshness (`<= max_stale_days`); returns IST timestamps and `model_version`.
- `GET /forecast` — Protected by `X-API-Key` (`AEROAI_API_KEY`, constant-time `hmac.compare_digest`; fails closed unless `AEROAI_ENV=dev`). Returns Pydantic-validated `ForecastResponse` with `forecast_for`, `forecast_target_ist`, `forecast_generated_at_ist`, `based_on_data_through`, `latest_observation_ist`, `forecast_horizon`, `predicted_aqi`, `category`, `model_name`, `model_version`, `prediction_type: "model_estimate"`, and `is_official_cpcb_forecast: false`.
- `GET /status` — Read-only operational summary from `data/monitoring/*.json` (no secrets exposed).
- `GET /metrics/` — Prometheus exposition endpoint (`aeroai_requests_total`, `aeroai_request_seconds`, `aeroai_forecast_predictions_total`, `aeroai_forecast_errors_total`, `aeroai_last_forecast_aqi`, `aeroai_data_age_days`, `aeroai_data_freshness_status`, `aeroai_data_quality_ok`, `aeroai_pipeline_ok`, `aeroai_drift_share_flagged`, `aeroai_forecast_weather_failures_total`).

---

## 9. Streamlit Dashboard (`streamlit_app.py`)

Six structured tabs backed by `configs/config.yaml`, `data/processed/*`, `data/monitoring/*`, and live API/monitoring probes:
1. **Overview:** Dynamic IST clock vs latest CPCB observation vs latest complete hour, freshness warnings, observed daily AQI vs model forecast estimate, hourly rolling indicator caption, champion & quality summary.
2. **Historical AQI:** Switchable between **Daily (CPCB-method)** and **Hourly (Concentrations & Non-Official Rolling Estimate)** with honest gap rendering (no interpolation).
3. **Forecast:** Horizon, target timestamp, latest input timestamp, model version, and model-estimate disclaimer.
4. **Model Performance:** Walk-forward comparison table (MAE, RMSE, R², skill, folds won, fold RMSEs), charts, promotion gate status, and SHA256 integrity verification.
5. **Data Quality & Pipeline:** Raw/processed/cleaned row counts, dropped/duplicate/out-of-range counts, cleaning summary, and live `pipeline_status.json` table.
6. **API & Monitoring:** Live FastAPI `/health`, `/ready`, `/metrics/` parsing, Prometheus/Grafana health checks, and local MLflow run history from `data/mlflow/mlflow.db`.

---

## 10. MLOps, Monitoring & CI/CD

- **MLflow:** Configured in `configs/config.yaml` (`experiment: aeroai-v2-proxy-final`, `tracking_uri: http://127.0.0.1:5001`). Falls back gracefully to local `sqlite:///data/mlflow/mlflow.db` if the MLflow HTTP server is not running, or skips cleanly if MLflow is disabled/uninstalled. Local `data/mlflow/` is gitignored.
- **Prometheus & Grafana:** Native local configs in `monitoring/prometheus.yml` (scrapes `127.0.0.1:8000/metrics/`), `monitoring/alerts.yml` (`AeroAIDataStale`, `AeroAIFeatureDrift`, `AeroAIApiDown`, `AeroAIDataQualityFailed`, `AeroAIPipelineFailed`), and `monitoring/grafana/provisioning/`.
- **GitHub Actions (`.github/workflows/ci.yml`):** 10-job pipeline covering Ruff lint & format check, pytest, Bandit/pip-audit/Gitleaks/Trivy scans, CPCB release download (`data-v1`), hourly ingestion & validation, cleaning & feature build, walk-forward candidate training & drift, statistical + SHA256 promotion gate with safe restoration of `champion-current` / `champion-v1`, champion release publishing on `rebuild-v2`, FastAPI verification, and consolidated run summary. Docker was intentionally excluded from scope.

---

## 11. Setup & Running Locally

### Installation
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[serve,dev,track,dashboard]"
cp .env.example .env   # set AEROAI_API_KEY
```

### Environment Variables
- `AEROAI_API_KEY`: Required for `/forecast` unless `AEROAI_ENV=dev`.
- `AEROAI_ENV`: Set `dev` for local development without an API key.
- `AEROAI_CONFIG`: Optional custom path to `config.yaml`.
- `AEROAI_API_URL`, `AEROAI_PROMETHEUS_URL`, `AEROAI_GRAFANA_URL`: Optional dashboard service URLs.

### Run Complete Pipeline
```bash
python -m aeroai.cli refresh
python -m aeroai.cli ingest
python -m aeroai.cli clean
python -m aeroai.cli weather
python -m aeroai.cli build
python -m aeroai.cli train --candidate-only
python -m aeroai.cli drift
python scripts/promote_candidate.py
python -m aeroai.cli forecast --allow-stale   # omit --allow-stale when data age <= max_stale_days
```
Or run the full local validation script:
```bash
./scripts/run_all_8_steps.sh
```

### Launch Services
```bash
# 1. FastAPI backend (port 8000)
uvicorn aeroai.serve.api:app --host 127.0.0.1 --port 8000

# 2. Streamlit dashboard (port 8501)
streamlit run streamlit_app.py

# 3. Optional local MLflow UI (port 5001)
mlflow ui --backend-store-uri sqlite:///data/mlflow/mlflow.db --host 127.0.0.1 --port 5001

# 4. Optional local Prometheus (port 9090)
prometheus --config.file=monitoring/prometheus.yml
```

### Run Tests & Security Checks
```bash
make lint
make test
make scan
```

---

## 12. Known Limitations

1. **Manual CPCB 15-minute CSV updates:** CPCB's 2026 download portal does not offer an unauthenticated API; when raw CSVs are older than `max_stale_days` (3 days), `/ready` and `/forecast` intentionally fail closed (`503`) rather than serving stale data as live.
2. **Single monitoring station:** Only Doon University (`site_5594`) is available in CPCB for Dehradun, so spatial cross-station features are unavailable.
3. **Daily target horizon:** Forecasts predict the next calendar day's official-method daily AQI rather than 24 separate future hourly steps.
4. **Linear vs tree competitiveness:** On the 70-feature dataset, Ridge (`RMSE 28.49`) is marginally lower in RMSE than XGBoost (`RMSE 28.93`, MAE `19.88`), and both can lose to persistence during low-variance pre-monsoon periods.
5. **Grafana runtime:** Grafana is provisioned via `monitoring/grafana/provisioning/` but is not installed locally in this environment, so live Grafana rendering requires starting a local `grafana-server` instance.
