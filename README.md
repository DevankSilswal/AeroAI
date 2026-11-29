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
# put the CPCB Data Repository 15-min yearly csv files in data/raw/cpcb/ (see Data below)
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
CPCB repository. Source: CPCB Data Repository (airquality.cpcb.gov.in/ccr, "Data Repository",
15 min, one csv per year: `Raw_Data_<year>_site_5594_..._15M.csv`). Do not use the "AQI
Repository" files (hourly AQI only, no concentrations). The station starts in 2022-04;
earlier years are empty files and must not be placed in `data/raw/cpcb/`.
Current data: 2022-04-22 to 2026-11-28. 15-minute readings become hourly means when >= 75 % of
the readings are present; wind direction is averaged as a vector; timestamps are local IST.
The Vonter/india-cpcb-aqi consolidation matches these files value-for-value (checked 2022-2025)
but its `Timestamp` is tagged UTC while holding IST, so use the original CSVs.
`scripts/fetch_cpcb_station.py` can still pull 2022-2025 from that consolidation (ODbL).
CPCB's own download API changed in 2026, so the yearly files are downloaded by hand.

## Pipeline
`data/raw/cpcb/*` → `aeroai.ingest.cpcb` → `validate` (hard quality gates) → `hourly.parquet`
→ `aqi.daily_aqi` (CPCB rules: ≥16 h/day, 8-h CO/O3, ≥3 pollutants incl. PM) → `features`
(day *t* → predicts AQI *t+1*, leakage-tested) → `train` (persistence / climatology / ridge /
XGBoost, expanding-window folds, per-season RMSE) → gate → `models/champion/model.json`
(native XGBoost JSON, no pickle) → FastAPI `/forecast`.

## Promotion gate
XGBoost is eligible only if it beats persistence RMSE by ≥ 5 %, wins ≥ 60 % of the
walk-forward folds, and the lower bound of the 90 % block-bootstrap skill interval is above
zero. Thresholds live in `configs/config.yaml`.

CI trains into `models/candidate/` with `aeroai train --candidate-only`; it never writes the
active champion during evaluation. `scripts/promote_candidate.py` checks the statistical
report, rejects forced promotions, verifies the candidate SHA256 against its metadata, and
atomically replaces the restored champion only after every check passes. If the gate fails or
the candidate is missing, the prior champion is retained. The original `champion-v1` GitHub
Release remains an immutable recovery point; approved promotions update the separate
`champion-current` release. CI artifacts carry data and models only between jobs in one run.

## CI stages
GitHub Actions presents separate jobs for code quality, security, CPCB raw data, ingest and
validation, daily AQI construction, walk-forward model comparison, champion promotion,
forecast API verification, final summary, and Docker verification. The API smoke test uses a
temporary CI-only stale-data allowance so a fixed historical CPCB snapshot can exercise real
model inference; production freshness enforcement remains unchanged.

## Monitoring
Prometheus scrapes `/metrics` (request count/latency, last forecast, data age, share of drifted
features); Grafana is provisioned with the Prometheus datasource; alert rules for stale data,
sustained drift and API down are in `monitoring/alerts.yml`. MLflow tracks training runs
(`mlflow.enabled: true`).
Drift: the last 60 days vs the same season of earlier years, PSI per feature, each compared with
its own noise level (PSI between random 60-day blocks of the history). On this station that noise
level is high (median ~3.4 on 2022-2025 data), so the detector only catches large shifts such as
a failing sensor; it is not a substitute for monitoring forecast error.

## Security
API-key auth (constant-time compare, fails closed if unset), non-root read-only container with
dropped capabilities, services bound to 127.0.0.1, no pickle model loading, secrets only via
`.env`. CI runs ruff, pytest, bandit, pip-audit, gitleaks and Trivy; pre-commit runs
ruff/gitleaks/bandit.

## Status - read before trusting anything
* Tests: 40 passing; ruff and bandit clean.
* Real-data run on 2022-04..2026-11-28 (walk-forward, 4 folds x 90 days; next-day AQI RMSE):
  persistence 38.2, ridge 35.2, **XGBoost 33.7** (skill +11.6 %, wins 3 of 4 folds), climatology
  52.0; the first model was promoted by the gate in force at that time (no CI condition). The gate
  now also requires the 90 % block-bootstrap CI of the skill to be above 0, so it must be re-run.
  The same model on 2022-2025 only had skill +1.6 % (not promoted): the evidence is sensitive to
  which season the last folds cover. Per-fold: it beats persistence strongly in post-monsoon and
  loses in pre-monsoon.
* Sub-index forecasting (per-pollutant models, AQI = max) was tried and is **not** better
  (RMSE 25.5 vs 25.2 for the direct model on 2022-2025); kept only as an optional experiment.
* An earlier run of this project shifted timestamps by 5.5 h (trusted the "UTC" tag); numbers
  from before that fix are invalid.
* Only 1,042 of 1,350 days have a valid AQI (station outages, e.g. 27 Sep - 16 Oct 2025).
* AQI is Ozone-dominated on ~34 % of days, PM10 32 %, PM2.5 24 %, CO 10 %. Gas-sensor levels
  vary a lot between years; this is why the drift detector uses data-calibrated thresholds.
* Verified on a Mac: Open-Meteo weather download, local API, and the Docker compose stack (api
  healthy and serving /forecast from the container; Prometheus, Grafana, MLflow up). Not yet
  verified: Prometheus alert rules firing, Grafana dashboards, MLflow-tracked training runs.
* Diwali dates in `config.yaml` should be verified.

## Roadmap
1. Forecast sub-indices (PM2.5, PM10, Ozone, CO) separately and take the max, instead of one
   model on the mixed AQI target. Add 2026 data.
2. Forecast-time weather (Open-Meteo *forecast* API) instead of same-day observations.
3. Quantile/uncertainty output; multi-station features if more Dehradun stations are available.
4. GPU deep models (LSTM/TFT) on Colab/Kaggle, compared on the same folds.
5. Scheduled retraining workflow, Terraform + deployment, Evidently reports.
