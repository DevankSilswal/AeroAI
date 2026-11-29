# AeroAI v2 — Dehradun AQI forecasting (rebuild)

Next-day AQI forecasting from CPCB station history, with walk-forward evaluation, a
promotion gate, drift monitoring, a secured API and a DevOps/security toolchain.

## Why a rebuild
The first version trained on 292 daily rows (2024 only), validated on one Oct–Dec split, used
same-day features only, and **did not beat the persistence baseline** (RMSE 56.2 vs 53.3).
v2 fixes the foundation: multi-year hourly CPCB data, lag/rolling/calendar/event features,
walk-forward CV across seasons, and a gate that refuses to promote a model that cannot beat
persistence.

## Quick start
```bash
python3.12 -m venv .venv && source .venv/bin/activate
make install
cp .env.example .env          # set AEROAI_API_KEY and GRAFANA_PASSWORD
python scripts/fetch_cpcb_station.py   # Doon University (site_5594) 15-min data, 2022-2025
python scripts/fetch_cpcb_direct.py --year 2026   # current year, straight from CPCB
make data                     # ingest -> validate -> weather -> daily AQI
make train                    # walk-forward eval, promotion gate, drift report
make serve                    # dev API on :8000   (or: make up  for the full stack)
```
CPCB CCR csv/xlsx exports dropped into `data/raw/cpcb/` are also supported (local IST
timestamps). The Vonter parquet's `Timestamp` is tagged UTC but holds IST wall-clock times
(verified: solar radiation peaks at 12:00); the loader keeps them as-is and `ingest` fails if
solar radiation ever peaks outside 10:00-14:00.

## Data
Station: **Doon University, Dehradun - UKPCB (`site_5594`)**, the only Dehradun station in the
consolidated CPCB repository (Vonter/india-cpcb-aqi, ODbL; underlying data (c) CPCB - keep
attribution when sharing derived data). Coverage: 2022-04-22 to 2025-12-31. 15-minute readings
become hourly means when >= 75 % of the readings are present; wind direction is averaged as a
vector. 2026 is not in that dataset: `scripts/fetch_cpcb_direct.py` pulls the current-year file
from the CPCB Data Repository; read its "newest reading" line, freshness is up to CPCB.

## Pipeline
`data/raw/cpcb/*` → `aeroai.ingest.cpcb` → `validate` (hard quality gates) → `hourly.parquet`
→ `aqi.daily_aqi` (CPCB rules: ≥16 h/day, 8-h CO/O3, ≥3 pollutants incl. PM) → `features`
(day *t* → predicts AQI *t+1*, leakage-tested) → `train` (persistence / climatology / ridge /
XGBoost, expanding-window folds, per-season RMSE) → gate → `models/champion/model.json`
(native XGBoost JSON, no pickle) → FastAPI `/forecast`.

## Promotion gate
XGBoost is promoted only if it beats persistence RMSE by ≥ 5 % **and** wins ≥ 60 % of the
walk-forward folds. Otherwise nothing is deployed. Thresholds live in `configs/config.yaml`.

## Monitoring
Prometheus scrapes `/metrics` (request count/latency, last forecast, data age, max PSI);
Grafana is provisioned with the Prometheus datasource; alert rules for stale data, sustained
drift and API down are in `monitoring/alerts.yml`. MLflow tracks training runs
(`mlflow.enabled: true`). Drift = PSI of the last 60 days against the same season of earlier
years.

## Security
API-key auth (constant-time compare, fails closed if unset), non-root read-only container with
dropped capabilities, services bound to 127.0.0.1, no pickle model loading, secrets only via
`.env`. CI runs ruff, pytest, bandit, pip-audit, gitleaks and Trivy; pre-commit runs
ruff/gitleaks/bandit.

## Status - read before trusting anything
* Tests: 32 passing; ruff and bandit clean.
* Real-data baseline on 2022-2025 (walk-forward, 4 folds x 90 days; next-day AQI RMSE):
  persistence 25.6, ridge 26.3, **XGBoost 25.2** (skill +1.6 %, wins 2 of 4 folds), climatology
  52.7. Winter is the hard season (persistence RMSE 37). The gate requires >= 5 % skill, so
  **no model is promoted yet**. Not comparable with the old repo's RMSE 56 (different period,
  single split).
* An earlier run of this project shifted timestamps by 5.5 h (trusted the "UTC" tag); numbers
  from before that fix are invalid.
* Only 1,042 of 1,350 days have a valid AQI (station outages, e.g. 27 Sep - 16 Oct 2025).
* AQI is Ozone-dominated on ~34 % of days, PM10 32 %, PM2.5 24 %, CO 10 %. Gas-sensor levels
  vary a lot between years, so drift alerts on gases are expected until calibrated against
  history.
* Open-Meteo weather download verified on a Mac (43,824 rows); Docker/compose stack has **not**
  been executed yet.
* Diwali dates in `config.yaml` should be verified.

## Roadmap
1. Forecast sub-indices (PM2.5, PM10, Ozone, CO) separately and take the max, instead of one
   model on the mixed AQI target. Add 2026 data.
2. Forecast-time weather (Open-Meteo *forecast* API) instead of same-day observations.
3. Quantile/uncertainty output; multi-station features if more Dehradun stations are available.
4. GPU deep models (LSTM/TFT) on Colab/Kaggle, compared on the same folds.
5. Scheduled retraining workflow, Terraform + deployment, Evidently reports.
