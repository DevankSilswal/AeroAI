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
python -m venv .venv && source .venv/bin/activate
make install
cp .env.example .env          # set AEROAI_API_KEY and GRAFANA_PASSWORD
# 1. put real CPCB CCR exports (csv/xlsx) into data/raw/cpcb/
make data                     # ingest -> validate -> weather -> daily AQI
make train                    # walk-forward eval, promotion gate, drift report
make serve                    # dev API on :8000   (or: make up  for the full stack)
```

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

## Status — read before trusting anything
* Tests: 19 passing; ruff and bandit clean.
* The full pipeline has been run **only on synthetic data** (`scripts/make_synthetic.py`).
  Metrics from it mean nothing and must not be quoted.
* The CPCB parser is written against the usual CCR export shape but **not yet tested on a real
  export** — send a sample and `ALIASES` / date format get adjusted.
* Open-Meteo weather download and the Docker/compose stack have **not been executed** yet
  (no network access / no Docker in the build sandbox).
* Diwali dates in `config.yaml` should be verified.

## Roadmap
1. Real CPCB data → real baseline numbers.
2. Forecast-time weather (Open-Meteo *forecast* API) instead of same-day observations.
3. Quantile/uncertainty output; multi-station features if more Dehradun stations are available.
4. GPU deep models (LSTM/TFT) on Colab/Kaggle, compared on the same folds.
5. Scheduled retraining workflow, Terraform + deployment, Evidently reports.
