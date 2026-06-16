# Architecture

## Overview

The repository implements the full lifecycle of a tabular ML model as a set of
small, testable components. Each stage has a single responsibility and a clear
input/output contract, which is what makes the pipeline reproducible and CI-able.

## Components

### 1. Configuration (`churn/config.py`)
Typed Pydantic models load `config/config.yaml`. The active file can be
overridden with `CHURN_CONFIG`. Runtime paths (data, models, reports) resolve
against the current working directory so behaviour is identical from the repo
root or the container's `/app` WORKDIR.

### 2. Data (`churn/data/`)
- **`generate.py`** — a seeded synthetic generator. Churn is sampled from a
  logistic model of the features, so the signal is learnable but noisy. The
  generator's intercept is calibrated to hit a target base rate.
- **`schema.py`** — a `pandera` `DataFrameSchema` validating dtypes, ranges, and
  category membership. Invalid data raises *before* training or serving.
- **`preprocess.py`** — loads (generating if missing), validates, and performs a
  stratified train/val/test split.

### 3. Features (`churn/features/build.py`)
A single `ColumnTransformer` — median-impute + standard-scale numerics,
mode-impute + one-hot encode categoricals (`handle_unknown="ignore"`). The
**same** object is fit during training and serialized into the model bundle, so
serving applies identical transforms. This eliminates train/serve skew.

### 4. Training (`churn/models/train.py`)
Fits an `XGBClassifier` with early stopping on the validation split. Produces a
**bundle** (`joblib`) containing the fitted preprocessor, the fitted model, the
decision threshold, feature metadata, and val/test metrics. Logs params,
metrics, and artifacts to MLflow; model-registry registration is attempted and
gracefully skipped on the file store (which doesn't support a registry).

### 5. Serving (`churn/api/`)
FastAPI app. A lifespan hook loads the bundle at startup; the service stays up
even if no model exists yet (returns `503` on predict until one is trained).
Pydantic schemas validate every request. Endpoints: `/predict`,
`/predict/batch`, `/health`, `/model/info`.

### 6. Monitoring (`churn/monitoring/drift.py`)
Compares a current batch to a reference slice:
- numeric features → Population Stability Index (PSI) + two-sample KS test;
- categorical features → categorical PSI + chi-square test of independence.
A feature is flagged when PSI exceeds the threshold or the test is significant.
Output is a standalone HTML report.

### 7. Packaging & CI
- **Dockerfile** — multi-stage; the runtime image bakes a trained model so the
  container serves immediately.
- **docker-compose** — API + a local MLflow tracking server.
- **GitHub Actions** — `lint → test → docker build` on every push/PR.

## Data contract

| Column                | Type   | Notes                                   |
|-----------------------|--------|-----------------------------------------|
| `tenure_months`       | int    | 0–72                                    |
| `monthly_charges`     | float  | ≥ 0                                     |
| `total_charges`       | float  | ≥ 0                                     |
| `num_support_tickets` | int    | ≥ 0                                     |
| `contract`            | cat    | Month-to-month / One year / Two year    |
| `payment_method`      | cat    | Electronic check / Mailed check / …     |
| `internet_service`    | cat    | DSL / Fiber optic / No                  |
| `has_dependents`      | cat    | Yes / No                                |
| `churn`               | int    | target, 0/1                             |

## Design choices

- **Bundle over raw model** — shipping the preprocessor *with* the model is the
  single biggest defence against train/serve skew.
- **No keys to run** — synthetic data + local MLflow + scipy drift means the
  whole thing runs in CI and on a laptop with zero secrets.
- **cwd-relative paths** — one resolution rule that works locally and in Docker.
