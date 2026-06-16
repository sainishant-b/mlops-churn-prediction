# Churn Prediction — MLOps Pipeline

[![CI](https://github.com/sainishant-b/mlops-churn-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/sainishant-b/mlops-churn-prediction/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11-blue)
![License](https://img.shields.io/badge/license-MIT-green)

End-to-end **MLOps** pipeline for customer-churn prediction. The focus is the
*production lifecycle* — reproducible data, validated inputs, tracked
experiments, a packaged model, a tested API, containerization, drift
monitoring, and CI — not just a notebook with a model in it.

> **Runs with zero API keys.** Data is generated synthetically, experiment
> tracking is local (MLflow file store), and drift monitoring uses
> numpy/scipy. Cloud/keyed integrations are optional and documented in
> [`docs/SECRETS.md`](docs/SECRETS.md).

---

## Architecture

```
            ┌──────────────┐   validate    ┌──────────────┐
            │  synthetic   │──────────────▶│   pandera    │
            │ data (numpy) │   (schema)    │  validation  │
            └──────────────┘               └──────┬───────┘
                                                  │
                              stratified split    ▼
                                          ┌──────────────────┐
                                          │ sklearn feature  │
                                          │  ColumnTransformer│
                                          └────────┬─────────┘
                                                   ▼
   ┌──────────┐   log params/metrics    ┌──────────────────┐
   │  MLflow  │◀────────────────────────│  XGBoost train   │
   │ tracking │   register model        │ (early stopping) │
   └──────────┘                         └────────┬─────────┘
                                                 │ joblib bundle
                              ┌──────────────────┼───────────────────┐
                              ▼                  ▼                   ▼
                      ┌──────────────┐   ┌──────────────┐   ┌──────────────┐
                      │  FastAPI     │   │  drift report │   │   pytest     │
                      │  /predict    │   │  PSI + KS     │   │  unit + integ│
                      └──────┬───────┘   └──────────────┘   └──────────────┘
                             ▼
                      ┌──────────────┐
                      │ Docker image │  ── docker compose ──▶ api + mlflow
                      └──────────────┘
```

See [`docs/architecture.md`](docs/architecture.md) for the component-by-component
breakdown.

## What this demonstrates

| MLOps capability        | Implementation                                            |
|-------------------------|-----------------------------------------------------------|
| Reproducible data       | Seeded synthetic generator (`churn.data.generate`)        |
| Data validation         | `pandera` schema enforced before train/serve              |
| Feature engineering     | `sklearn` `ColumnTransformer` reused by train **and** serve |
| Experiment tracking     | MLflow params/metrics/artifacts + best-effort registry    |
| Model packaging         | Self-contained `joblib` bundle (preprocessor + model)     |
| Serving                 | FastAPI with Pydantic validation, batch + single predict  |
| Containerization        | Multi-stage Dockerfile, `docker-compose` (api + mlflow)   |
| Monitoring              | PSI + KS / chi-square drift report (HTML)                 |
| Testing                 | `pytest` unit + integration, coverage gate                |
| Quality gates           | `ruff` + `black` + `pre-commit`                           |
| CI/CD                   | GitHub Actions: lint → test → docker build                |

## Project structure

```
mlops-churn-prediction/
├── config/config.yaml          # single source of configuration
├── src/churn/
│   ├── config.py               # typed config loader (pydantic)
│   ├── data/                   # generate, schema (pandera), preprocess
│   ├── features/build.py       # ColumnTransformer
│   ├── models/                 # train (XGBoost+MLflow), predict
│   ├── monitoring/drift.py     # PSI + KS drift report
│   ├── api/                    # FastAPI app + Pydantic schemas
│   └── pipeline.py             # generate → train entrypoint
├── tests/                      # pytest unit + integration
├── Dockerfile / docker-compose.yml
├── .github/workflows/ci.yml
└── docs/                       # architecture, model card, SECRETS
```

## Quickstart

Requires Python 3.11. [`uv`](https://github.com/astral-sh/uv) recommended (the
machine's default Python may be too new for ML wheels — `uv` pins 3.11).

```bash
# 1. create env + install
uv venv --python 3.11
uv pip install -e ".[dev]"

# 2. run the whole pipeline (generate data + train, no keys needed)
python -m churn.pipeline --no-mlflow      # or: make data && make train

# 3. serve
uvicorn churn.api.main:app --reload       # http://localhost:8000/docs

# 4. score a customer
python scripts/smoke_request.py
```

> On Windows without `make`, run the `python -m ...` / `uvicorn` commands
> directly (the Makefile just wraps them).

## API

| Method | Path             | Purpose                          |
|--------|------------------|----------------------------------|
| GET    | `/health`        | liveness + `model_loaded` flag   |
| GET    | `/model/info`    | metrics + training metadata      |
| POST   | `/predict`       | score one customer               |
| POST   | `/predict/batch` | score many customers             |

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "tenure_months": 2, "monthly_charges": 99.0, "total_charges": 198.0,
  "num_support_tickets": 5, "contract": "Month-to-month",
  "payment_method": "Electronic check", "internet_service": "Fiber optic",
  "has_dependents": "No"
}'
# -> {"churn_probability": 0.83, "churn_label": 1, "threshold": 0.5}
```

## Experiment tracking (MLflow)

```bash
python -m churn.models.train          # logs a run to ./mlruns
mlflow ui                             # http://localhost:5000
```

## Drift monitoring

```bash
python -m churn.monitoring.drift      # writes reports/drift_report.html
```
PSI > `0.2` or a significant KS / chi-square test flags a feature as drifted.
The CLI simulates a shifted batch so you can see detection working immediately.

## Testing

```bash
pytest                 # unit + integration with coverage
ruff check src tests   # lint
black --check src tests # format check
```

## Docker

```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api          # model is baked into the image

# or the full stack (api + mlflow tracking server):
docker compose up --build
```

## Configuration

Everything is driven by [`config/config.yaml`](config/config.yaml). Point at a
different file with `CHURN_CONFIG=/path/to/config.yaml`.

## Roadmap & deferred keys

- [`ROADMAP.md`](ROADMAP.md) — what's built and what's next.
- [`docs/SECRETS.md`](docs/SECRETS.md) — the (optional) API keys for cloud
  deploy / real data / hosted tracking, to add once you're ready.

## License

MIT — see [`LICENSE`](LICENSE).
