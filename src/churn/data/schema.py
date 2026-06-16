"""Pandera schema for validating raw churn data before training/serving.

Defensive import handles both the legacy (`import pandera as pa`) and the
namespaced (`import pandera.pandas as pa`) layouts across pandera versions.
"""

from __future__ import annotations

import pandas as pd

try:  # pandera >= 0.20 namespaced API
    import pandera.pandas as pa
    from pandera.pandas import Check, Column, DataFrameSchema
except ImportError:  # pragma: no cover - older pandera
    import pandera as pa
    from pandera import Check, Column, DataFrameSchema

from churn.data.generate import CONTRACTS, INTERNET, PAYMENT_METHODS, YES_NO

CHURN_SCHEMA = DataFrameSchema(
    {
        "tenure_months": Column(int, Check.in_range(0, 72), nullable=False),
        "monthly_charges": Column(float, Check.in_range(0, 1000), nullable=False),
        "total_charges": Column(float, Check.ge(0), nullable=False),
        "num_support_tickets": Column(int, Check.ge(0), nullable=False),
        "contract": Column(str, Check.isin(CONTRACTS)),
        "payment_method": Column(str, Check.isin(PAYMENT_METHODS)),
        "internet_service": Column(str, Check.isin(INTERNET)),
        "has_dependents": Column(str, Check.isin(YES_NO)),
        "churn": Column(int, Check.isin([0, 1])),
    },
    coerce=True,
    strict=False,  # allow extra columns such as customer_id
)


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Validate a DataFrame against the churn schema, returning the coerced frame.

    Raises ``pandera.errors.SchemaError`` on the first failing check.
    """
    return CHURN_SCHEMA.validate(df, lazy=False)


__all__ = ["CHURN_SCHEMA", "validate", "pa"]
