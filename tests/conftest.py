"""Shared pytest fixtures."""

from __future__ import annotations

import pandas as pd
import pytest

from churn.config import Settings, get_settings
from churn.data.generate import generate_dataframe
from churn.data.preprocess import DataSplits, split_data


@pytest.fixture(scope="session")
def settings() -> Settings:
    return get_settings()


@pytest.fixture(scope="session")
def small_df() -> pd.DataFrame:
    """A small but learnable dataset for fast tests."""
    return generate_dataframe(n_samples=2000, churn_rate=0.3, seed=0)


@pytest.fixture(scope="session")
def splits(small_df: pd.DataFrame, settings: Settings) -> DataSplits:
    return split_data(small_df, settings)


@pytest.fixture(scope="session")
def trained_bundle(splits: DataSplits, settings: Settings) -> dict:
    """Train once per session; also persists the bundle for the API tests."""
    from churn.models.train import train

    bundle, _ = train(settings, splits=splits, log_to_mlflow=False)
    return bundle
