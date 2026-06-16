# Secrets & API Keys (deferred)

**Nothing in this repo needs a key to run, train, test, or serve.** Everything
below is *optional* — add it only when you want to take the project from a local
demo to a hosted/real-data setup.

When you add any of these, put them in a local `.env` (already git-ignored) or in
**GitHub → Settings → Secrets and variables → Actions**. Never commit them.

---

## 1. Real dataset — Kaggle (optional)
Swap the synthetic generator for the real *Telco Customer Churn* dataset.

| Variable | Where to get it |
|----------|-----------------|
| `KAGGLE_USERNAME` | kaggle.com → Account → Create New API Token |
| `KAGGLE_KEY`      | same token file (`kaggle.json`) |

```bash
export KAGGLE_USERNAME=... KAGGLE_KEY=...
kaggle datasets download -d blastchar/telco-customer-churn -p data/raw --unzip
```
Then adapt `churn/data/preprocess.py` to read the CSV and map columns to the
schema in `churn/data/schema.py`.

## 2. Hosted experiment tracking (optional)
Local MLflow needs no key. For a remote tracking server or Weights & Biases:

| Variable | Purpose |
|----------|---------|
| `MLFLOW_TRACKING_URI`       | URL of a remote MLflow server |
| `MLFLOW_TRACKING_USERNAME` / `MLFLOW_TRACKING_PASSWORD` | basic auth, if enabled |
| `WANDB_API_KEY`             | only if you add Weights & Biases |

## 3. Cloud deployment (optional)
Pick one target; add the matching secret to GitHub Actions to enable a deploy job.

| Target | Secret(s) |
|--------|-----------|
| Docker Hub / GHCR | `DOCKERHUB_USERNAME`, `DOCKERHUB_TOKEN` (or `GITHUB_TOKEN` for GHCR) |
| Render            | `RENDER_API_KEY`, `RENDER_SERVICE_ID` |
| Fly.io            | `FLY_API_TOKEN` |
| AWS (ECR/ECS)     | `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION` |

## 4. Container registry push (optional)
The CI `docker-build` job currently only *builds*. To also push, add registry
credentials above and extend `.github/workflows/ci.yml` with a login + push step.

---

### Checklist when you're ready to go beyond local
- [ ] Add the secret(s) to GitHub Actions (and a local `.env` for dev)
- [ ] Confirm `.env` is git-ignored (it is)
- [ ] Wire the secret into the relevant module / workflow
- [ ] Rotate any key that was ever printed or pasted somewhere shared
