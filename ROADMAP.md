# Roadmap

## ✅ Done (v0.1)

- [x] Reproducible synthetic data generator (no download / no key)
- [x] `pandera` schema validation before train & serve
- [x] sklearn `ColumnTransformer` feature pipeline (shared train/serve)
- [x] XGBoost training with early stopping
- [x] MLflow experiment tracking (+ best-effort model registry)
- [x] Self-contained `joblib` model bundle
- [x] FastAPI serving: `/predict`, `/predict/batch`, `/health`, `/model/info`
- [x] Multi-stage Dockerfile + `docker-compose` (api + mlflow)
- [x] Drift monitoring: PSI + KS + chi-square, HTML report
- [x] `pytest` unit + integration suite with coverage
- [x] `ruff` + `black` + `pre-commit`
- [x] GitHub Actions CI: lint → test → docker build

## 🔜 Next

- [ ] Swap synthetic data for the real Telco Churn dataset (Kaggle key — see `docs/SECRETS.md`)
- [ ] Hosted MLflow tracking server backed by Postgres + S3/MinIO
- [ ] Promote the model registry flow (Staging → Production) on a DB-backed store
- [ ] Hyperparameter search (Optuna) logged to MLflow
- [ ] SHAP explanations endpoint
- [ ] Scheduled drift job (GitHub Actions cron) that opens an issue on drift
- [ ] Deploy to a cloud host (Render / Fly.io / AWS ECS) — see `docs/SECRETS.md`
- [ ] Model + data versioning with DVC
- [ ] Prometheus metrics + Grafana dashboard for the API

## 💡 Stretch

- [ ] Online/streaming inference
- [ ] A/B test two model versions behind the API
- [ ] Feature store integration (Feast)
