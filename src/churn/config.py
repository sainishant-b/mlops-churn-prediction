"""Configuration models and loader.

Configuration lives in ``config/config.yaml`` (the single source of truth).
A different file can be selected with the ``CHURN_CONFIG`` environment variable,
which is handy for tests and alternate environments.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

# Fallback config bundled next to the source tree (used when not run from the
# project root, e.g. some installed-package scenarios).
_SRC_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "config.yaml"


class DataConfig(BaseModel):
    n_samples: int = 8000
    churn_rate: float = 0.27
    test_size: float = 0.2
    val_size: float = 0.1
    raw_path: str = "data/raw/churn.csv"
    reference_path: str = "data/processed/reference.csv"


class FeatureConfig(BaseModel):
    numeric: list[str]
    categorical: list[str]
    target: str = "churn"

    @property
    def all_features(self) -> list[str]:
        return [*self.numeric, *self.categorical]


class ModelConfig(BaseModel):
    # `model_` is a pydantic-protected prefix; disable the guard for this model.
    model_config = ConfigDict(protected_namespaces=())

    n_estimators: int = 300
    max_depth: int = 5
    learning_rate: float = 0.05
    subsample: float = 0.9
    colsample_bytree: float = 0.9
    min_child_weight: int = 2
    reg_lambda: float = 1.0
    early_stopping_rounds: int = 30
    artifact_dir: str = "models"
    model_filename: str = "churn_model.joblib"


class MLflowConfig(BaseModel):
    tracking_uri: str = "file:./mlruns"
    experiment_name: str = "churn-prediction"
    registered_model_name: str = "churn-xgb"


class MonitoringConfig(BaseModel):
    drift_threshold: float = 0.2
    ks_alpha: float = 0.05
    report_path: str = "reports/drift_report.html"


class APIConfig(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_path: str = "models/churn_model.joblib"
    title: str = "Churn Prediction API"
    version: str = "0.1.0"


class Settings(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    seed: int = 42
    data: DataConfig
    features: FeatureConfig
    model: ModelConfig
    mlflow: MLflowConfig
    monitoring: MonitoringConfig
    api: APIConfig

    def path(self, relative: str) -> Path:
        """Resolve a config-relative path against the current working directory.

        Data, model, and report paths are runtime outputs; resolving them against
        the cwd keeps behaviour identical whether running from the repo root or
        from the container's WORKDIR (`/app`).
        """
        p = Path(relative)
        return p if p.is_absolute() else Path.cwd() / p


def _config_path() -> Path:
    """Locate config.yaml: env override -> cwd -> source-bundled fallback."""
    env = os.getenv("CHURN_CONFIG")
    if env:
        return Path(env)
    cwd_config = Path.cwd() / "config" / "config.yaml"
    if cwd_config.exists():
        return cwd_config
    return _SRC_CONFIG_PATH


@lru_cache(maxsize=4)
def get_settings(config_path: str | None = None) -> Settings:
    """Load and cache settings from YAML."""
    path = Path(config_path) if config_path else _config_path()
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return Settings(**data)
