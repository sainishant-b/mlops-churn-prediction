"""Tests for the feature preprocessing pipeline."""

from __future__ import annotations

import numpy as np

from churn.features.build import build_preprocessor


def test_preprocessor_output_shape_and_scaling(splits, settings):
    pre = build_preprocessor(settings)
    X = pre.fit_transform(splits.X_train)
    # rows preserved; columns = numeric + one-hot expansion of categoricals
    assert X.shape[0] == len(splits.X_train)
    assert X.shape[1] > len(settings.features.numeric)
    # numeric columns come first and should be standard-scaled (~0 mean)
    n_numeric = len(settings.features.numeric)
    assert np.allclose(X[:, :n_numeric].mean(axis=0), 0, atol=1e-6)


def test_unknown_category_is_handled(splits, settings):
    pre = build_preprocessor(settings)
    pre.fit(splits.X_train)
    sample = splits.X_test.iloc[[0]].copy()
    sample["contract"] = "BrandNewContractType"
    # handle_unknown="ignore" => transform must not raise
    transformed = pre.transform(sample)
    assert transformed.shape[0] == 1
