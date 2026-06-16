"""Tests for data generation and schema validation."""

from __future__ import annotations

import pandas as pd
import pytest
from pandera.errors import SchemaError

from churn.data.generate import generate_dataframe
from churn.data.schema import validate

EXPECTED_COLUMNS = {
    "customer_id",
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "num_support_tickets",
    "contract",
    "payment_method",
    "internet_service",
    "has_dependents",
    "churn",
}


def test_generate_columns_and_size():
    df = generate_dataframe(n_samples=500, churn_rate=0.25, seed=1)
    assert len(df) == 500
    assert set(df.columns) == EXPECTED_COLUMNS


def test_generate_is_reproducible():
    a = generate_dataframe(500, 0.25, seed=42)
    b = generate_dataframe(500, 0.25, seed=42)
    pd.testing.assert_frame_equal(a, b)


def test_churn_rate_is_close_to_target():
    df = generate_dataframe(n_samples=8000, churn_rate=0.27, seed=3)
    assert abs(df["churn"].mean() - 0.27) < 0.05


def test_schema_accepts_valid_data():
    df = generate_dataframe(300, 0.3, seed=5)
    out = validate(df)
    assert len(out) == len(df)


def test_schema_rejects_bad_category():
    df = generate_dataframe(50, 0.3, seed=5)
    df.loc[0, "contract"] = "Lifetime"  # not an allowed category
    with pytest.raises(SchemaError):
        validate(df)


def test_schema_rejects_out_of_range_tenure():
    df = generate_dataframe(50, 0.3, seed=5)
    df.loc[0, "tenure_months"] = 999
    with pytest.raises(SchemaError):
        validate(df)
