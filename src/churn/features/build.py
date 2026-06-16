"""Reusable sklearn preprocessing pipeline shared by training and serving."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn.config import Settings, get_settings


def build_preprocessor(settings: Settings | None = None) -> ColumnTransformer:
    """Build a ColumnTransformer: impute+scale numeric, impute+one-hot categorical.

    ``handle_unknown="ignore"`` keeps serving robust to unseen categories.
    """
    settings = settings or get_settings()

    numeric_pipe = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, settings.features.numeric),
            ("cat", categorical_pipe, settings.features.categorical),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
