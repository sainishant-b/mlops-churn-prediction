"""Load, clean, and split the churn dataset."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from churn.config import Settings, get_settings
from churn.data.generate import write_dataset
from churn.data.schema import validate


@dataclass
class DataSplits:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series


def load_raw(settings: Settings | None = None) -> pd.DataFrame:
    """Load the raw dataset, generating it first if missing."""
    settings = settings or get_settings()
    raw_path = settings.path(settings.data.raw_path)
    if not raw_path.exists():
        write_dataset(settings)
    df = pd.read_csv(raw_path)
    return validate(df)


def split_data(df: pd.DataFrame, settings: Settings | None = None) -> DataSplits:
    """Stratified train/val/test split on the target column."""
    settings = settings or get_settings()
    target = settings.features.target
    features = settings.features.all_features

    X = df[features].copy()
    y = df[target].astype(int)

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=settings.data.test_size, stratify=y, random_state=settings.seed
    )
    # val_size is expressed as a fraction of the full dataset.
    val_fraction = settings.data.val_size / (1.0 - settings.data.test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_fraction, stratify=y_temp, random_state=settings.seed
    )

    return DataSplits(X_train, X_val, X_test, y_train, y_val, y_test)


def load_splits(settings: Settings | None = None) -> DataSplits:
    settings = settings or get_settings()
    return split_data(load_raw(settings), settings)
