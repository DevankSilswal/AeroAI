#!/usr/bin/env bash
set -euo pipefail
ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"

printf '\n========== 1/8 CODE QUALITY + SECURITY + TESTS ==========\n'
python -m pip install --upgrade pip
python -m pip install -e ".[serve,dev]"
ruff check src tests scripts
bandit -r src scripts -ll
pip-audit --skip-editable
python -m pytest -q

printf '\n========== 2/8 CPCB SOURCE COVERAGE AUDIT ==========\n'
python scripts/audit_cpcb_coverage.py data/raw/cpcb --allow-missing

printf '\n========== 3/8 CPCB INGEST + QUALITY VALIDATION ==========\n'
python -m aeroai.cli ingest
python - <<'PY'
import json
from pathlib import Path
p = Path("data/monitoring/quality_report.json")
report = json.loads(p.read_text())
assert report.get("ok") is True, report.get("errors")
assert report.get("rows", 0) > 0
print("Hourly rows:", report["rows"])
print("Coverage:", report["start"], "->", report["end"])
PY

printf '\n========== 4/8 BUILD DAILY CPCB AQI ==========\n'
CLEANING_ENABLED="$(python - <<'PY'
import yaml
from pathlib import Path
cfg = yaml.safe_load(Path("configs/config.yaml").read_text())
print(str(bool(cfg["quality"]["cleaning"]["enabled"])).lower())
PY
)"
if [[ "$CLEANING_ENABLED" == "true" ]]; then
  python -m aeroai.cli clean
fi
python -m aeroai.cli build

printf '\n========== 5/8 WALK-FORWARD TRAINING + BASELINES ==========\n'
python -m aeroai.cli train --candidate-only

test -s data/monitoring/training_report.json

printf '\n========== 6/8 FEATURE DRIFT REPORT ==========\n'
python -m aeroai.cli drift

test -s data/monitoring/drift_report.json

printf '\n========== 7/8 PROMOTION + CHAMPION SHA256 ==========\n'
test -s models/champion/model.json
test -s models/champion/metadata.json
python scripts/promote_candidate.py
python - <<'PY'
import hashlib, json
from pathlib import Path
p = Path("models/champion")
meta = json.loads((p / "metadata.json").read_text())
actual = hashlib.sha256((p / "model.json").read_bytes()).hexdigest()
assert meta.get("model_sha256") == actual, "Champion checksum mismatch"
print("Champion SHA256 verified:", actual)
PY

printf '\n========== 8/8 API TESTS + DOCKER BUILD ==========\n'
AEROAI_ENV=dev python -m pytest -q tests/test_api.py
# Docker image build is deterministic; runtime health/auth checks are also in .github/workflows/ci.yml.
docker build -t aeroai:local .

printf '\nALL LOCAL CHECKS PASSED. Push rebuild-v2 to run full GitHub Actions CI.\n'
