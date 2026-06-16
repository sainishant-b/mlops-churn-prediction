"""Inference utilities that load the trained bundle and score records."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from churn.config import get_settings


class ModelNotFoundError(FileNotFoundError):
    """Raised when no trained model bundle exists at the expected path."""


@lru_cache(maxsize=2)
def load_bundle(model_path: str | None = None) -> dict:
    """Load and cache the joblib model bundle."""
    import joblib

    settings = get_settings()
    path = settings.path(model_path or settings.api.model_path)
    if not Path(path).exists():
        raise ModelNotFoundError(
            f"No model bundle at {path}. Train one first: `python -m churn.models.train`."
        )
    return joblib.load(path)


def _to_frame(records: list[dict], bundle: dict) -> pd.DataFrame:
    columns = [*bundle["numeric"], *bundle["categorical"]]
    df = pd.DataFrame(records)
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")
    return df[columns]


def predict_proba(records: list[dict], bundle: dict | None = None) -> np.ndarray:
    """Return churn probabilities for a list of feature dicts."""
    bundle = bundle or load_bundle()
    df = _to_frame(records, bundle)
    X = bundle["preprocessor"].transform(df)
    return bundle["model"].predict_proba(X)[:, 1]


def predict(records: list[dict], bundle: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (probabilities, binary labels) using the bundle's threshold."""
    bundle = bundle or load_bundle()
    proba = predict_proba(records, bundle)
    threshold = bundle.get("threshold", 0.5)
    labels = (proba >= threshold).astype(int)
    return proba, labels
