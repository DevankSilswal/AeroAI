.PHONY: install lint test security scan refresh data train serve pipeline mlflow-train all
PY ?= python

install:
	$(PY) -m pip install -e ".[serve,dev,track]"

lint:
	ruff check src tests scripts streamlit_app.py
	ruff format --check src tests scripts streamlit_app.py

test:
	pytest -q

security:        ## quick: bandit + pip-audit only
	bandit -q -r src scripts -ll
	pip-audit --skip-editable

scan:            ## full: bandit, pip-audit, gitleaks, trivy (reports in reports/security/)
	./scripts/security_scan.sh

pipeline: data train   ## ingest -> weather -> build -> train -> drift

mlflow-train:    ## train and log the run to the MLflow container on :5000
	MLFLOW_TRACKING_URI=http://localhost:5000 $(PY) -m aeroai.cli train

refresh:         ## 3-tier refresh: primary CPCB CSV -> secondary data.gov.in -> backup OpenAQ
	$(PY) -m aeroai.cli refresh

data:            ## real CPCB files must be in data/raw/cpcb first
	$(PY) -m aeroai.cli ingest
	$(PY) -m aeroai.cli weather
	$(PY) -m aeroai.cli build

train:
	$(PY) -m aeroai.cli train
	$(PY) -m aeroai.cli drift

serve:
	AEROAI_ENV=dev uvicorn aeroai.serve.api:app --reload

all: lint test security
