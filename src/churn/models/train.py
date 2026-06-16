"""Train an XGBoost churn classifier and log to MLflow.

The trained artifact is a self-contained joblib *bundle* holding the fitted
preprocessor, the fitted model, the decision threshold, feature metadata, and
evaluation metrics. Serving loads exactly this bundle, so train and serve never
drift apart.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

from churn import __version__
from churn.config import Settings, get_settings
from churn.data.preprocess import DataSplits, load_splits
from churn.features.build import build_preprocessor


def compute_metrics(
    y_true: np.ndarray, proba: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    """Classification metrics at a probability threshold."""
    preds = (proba >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
    }


def _build_model(settings: Settings) -> XGBClassifier:
    mc = settings.model
    return XGBClassifier(
        n_estimators=mc.n_estimators,
        max_depth=mc.max_depth,
        learning_rate=mc.learning_rate,
        subsample=mc.subsample,
        colsample_bytree=mc.colsample_bytree,
        min_child_weight=mc.min_child_weight,
        reg_lambda=mc.reg_lambda,
        objective="binary:logistic",
        eval_metric="auc",
        early_stopping_rounds=mc.early_stopping_rounds,
        tree_method="hist",
        random_state=settings.seed,
        n_jobs=-1,
    )


def train(
    settings: Settings | None = None,
    *,
    splits: DataSplits | None = None,
    log_to_mlflow: bool = True,
) -> tuple[dict, Path]:
    """Train, evaluate, persist a bundle, and (optionally) log to MLflow.

    Returns the bundle dict and the path of the saved joblib artifact.
    """
    settings = settings or get_settings()
    splits = splits or load_splits(settings)

    preprocessor = build_preprocessor(settings)
    X_train = preprocessor.fit_transform(splits.X_train)
    X_val = preprocessor.transform(splits.X_val)
    X_test = preprocessor.transform(splits.X_test)

    model = _build_model(settings)
    model.fit(X_train, splits.y_train, eval_set=[(X_val, splits.y_val)], verbose=False)

    val_proba = model.predict_proba(X_val)[:, 1]
    test_proba = model.predict_proba(X_test)[:, 1]
    metrics = {
        "val": compute_metrics(splits.y_val.to_numpy(), val_proba),
        "test": compute_metrics(splits.y_test.to_numpy(), test_proba),
    }

    best_iter = getattr(model, "best_iteration", None)
    bundle = {
        "preprocessor": preprocessor,
        "model": model,
        "threshold": 0.5,
        "numeric": settings.features.numeric,
        "categorical": settings.features.categorical,
        "target": settings.features.target,
        "metrics": metrics,
        "best_iteration": int(best_iter) if best_iter is not None else settings.model.n_estimators,
        "trained_at": datetime.now(UTC).isoformat(),
        "package_version": __version__,
    }

    artifact_dir = settings.path(settings.model.artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifact_dir / settings.model.model_filename
    joblib.dump(bundle, model_path)
    (artifact_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    if log_to_mlflow:
        _log_mlflow(settings, model, bundle, model_path)

    return bundle, model_path


def _log_mlflow(settings: Settings, model: XGBClassifier, bundle: dict, model_path: Path) -> None:
    """Log params/metrics/artifacts to MLflow. Model-registry is best-effort.

    The file-based tracking store does not support the model registry, so the
    registration call is attempted and gracefully skipped if unavailable.
    """
    import mlflow

    mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
    mlflow.set_experiment(settings.mlflow.experiment_name)

    with mlflow.start_run():
        mlflow.log_params(
            {
                "n_estimators": settings.model.n_estimators,
                "max_depth": settings.model.max_depth,
                "learning_rate": settings.model.learning_rate,
                "subsample": settings.model.subsample,
                "colsample_bytree": settings.model.colsample_bytree,
                "min_child_weight": settings.model.min_child_weight,
                "reg_lambda": settings.model.reg_lambda,
                "best_iteration": bundle["best_iteration"],
                "seed": settings.seed,
            }
        )
        for split_name, vals in bundle["metrics"].items():
            mlflow.log_metrics({f"{split_name}_{k}": v for k, v in vals.items()})
        mlflow.log_artifact(str(model_path), artifact_path="bundle")

        try:
            import mlflow.xgboost

            # `name=` is the MLflow 3.x arg; fall back to `artifact_path=` on 2.x.
            try:
                mlflow.xgboost.log_model(
                    model,
                    name="model",
                    registered_model_name=settings.mlflow.registered_model_name,
                )
            except TypeError:
                mlflow.xgboost.log_model(
                    model,
                    artifact_path="model",
                    registered_model_name=settings.mlflow.registered_model_name,
                )
        except Exception as exc:  # noqa: BLE001 - registry optional on some stores
            print(f"[mlflow] model registry unavailable, logged without registration: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the churn model.")
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    parser.add_argument("--no-mlflow", action="store_true", help="Skip MLflow logging")
    args = parser.parse_args()

    settings = get_settings(args.config)
    bundle, path = train(settings, log_to_mlflow=not args.no_mlflow)
    test = bundle["metrics"]["test"]
    print(f"Saved model -> {path}")
    print(
        "Test metrics: "
        + ", ".join(f"{k}={v:.4f}" for k, v in test.items())
        + f"  (best_iteration={bundle['best_iteration']})"
    )


if __name__ == "__main__":
    main()
