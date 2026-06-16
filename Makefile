# Convenience targets. On Windows use `make` via Git Bash, or run the python commands directly.
.PHONY: help install data train serve test lint format drift docker-build docker-up clean

help:
	@echo "install      Create venv and install package + dev deps (uv)"
	@echo "data         Generate synthetic churn dataset"
	@echo "train        Train model + log to MLflow"
	@echo "serve        Run FastAPI app locally"
	@echo "test         Run pytest with coverage"
	@echo "lint         Run ruff + black --check"
	@echo "format       Auto-format with black + ruff --fix"
	@echo "drift        Generate drift report"
	@echo "docker-build Build API image"
	@echo "docker-up    Start api + mlflow via docker-compose"

install:
	uv venv --python 3.11
	uv pip install -e ".[dev]"

data:
	python -m churn.data.generate

train:
	python -m churn.models.train

serve:
	uvicorn churn.api.main:app --host 0.0.0.0 --port 8000 --reload

test:
	pytest

lint:
	ruff check src tests
	black --check src tests

format:
	ruff check --fix src tests
	black src tests

drift:
	python -m churn.monitoring.drift

docker-build:
	docker build -t churn-api:latest .

docker-up:
	docker compose up --build

clean:
	rm -rf .pytest_cache .coverage htmlcov mlruns reports models data/raw/*.csv data/processed/*.csv
