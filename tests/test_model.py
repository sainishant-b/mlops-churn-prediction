"""Tests for training and inference."""

from __future__ import annotations

import numpy as np

from churn.models.predict import predict, predict_proba


def test_bundle_structure(trained_bundle):
    for key in ("preprocessor", "model", "threshold", "metrics", "numeric", "categorical"):
        assert key in trained_bundle
    assert isinstance(trained_bundle["best_iteration"], int)


def test_model_has_signal(trained_bundle):
    # Synthetic data carries a learnable signal; AUC should beat random comfortably.
    assert trained_bundle["metrics"]["test"]["roc_auc"] > 0.7


def test_predict_proba_in_unit_interval(trained_bundle):
    records = [
        {
            "tenure_months": 2,
            "monthly_charges": 95.0,
            "total_charges": 190.0,
            "num_support_tickets": 4,
            "contract": "Month-to-month",
            "payment_method": "Electronic check",
            "internet_service": "Fiber optic",
            "has_dependents": "No",
        },
        {
            "tenure_months": 60,
            "monthly_charges": 40.0,
            "total_charges": 2400.0,
            "num_support_tickets": 0,
            "contract": "Two year",
            "payment_method": "Credit card",
            "internet_service": "DSL",
            "has_dependents": "Yes",
        },
    ]
    proba = predict_proba(records, trained_bundle)
    assert proba.shape == (2,)
    assert np.all((proba >= 0) & (proba <= 1))
    # high-risk customer should score higher than the loyal one
    assert proba[0] > proba[1]


def test_predict_returns_binary_labels(trained_bundle):
    records = [
        {
            "tenure_months": 2,
            "monthly_charges": 95.0,
            "total_charges": 190.0,
            "num_support_tickets": 4,
            "contract": "Month-to-month",
            "payment_method": "Electronic check",
            "internet_service": "Fiber optic",
            "has_dependents": "No",
        }
    ]
    proba, labels = predict(records, trained_bundle)
    assert set(np.unique(labels)).issubset({0, 1})
    assert labels.shape == proba.shape
