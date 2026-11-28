.PHONY: install lint test security data train serve up down all
PY ?= python

install:
	$(PY) -m pip install -e ".[serve,dev,track]"

lint:
	ruff check src tests scripts

test:
	pytest -q

security:
	bandit -q -r src -ll
	pip-audit --skip-editable

data:            ## real CPCB files must be in data/raw/cpcb first
	$(PY) -m aeroai.cli ingest
	$(PY) -m aeroai.cli weather
	$(PY) -m aeroai.cli build

train:
	$(PY) -m aeroai.cli train
	$(PY) -m aeroai.cli drift

serve:
	AEROAI_ENV=dev uvicorn aeroai.serve.api:app --reload

up:
	docker compose up -d --build

down:
	docker compose down

all: lint test security
