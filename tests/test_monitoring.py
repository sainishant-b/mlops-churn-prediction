"""Tests for drift detection."""

from __future__ import annotations

import numpy as np

from churn.monitoring.drift import (
    _simulate_current_batch,
    compute_drift,
    population_stability_index,
)


def test_psi_is_zero_for_identical_distributions():
    rng = np.random.default_rng(0)
    x = rng.normal(size=2000)
    assert population_stability_index(x, x) < 1e-6


def test_psi_is_large_for_shifted_distribution():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 3000)
    b = rng.normal(2.0, 1, 3000)
    assert population_stability_index(a, b) > 0.2


def test_compute_drift_flags_injected_shift(small_df, settings):
    reference = small_df.copy()
    current = _simulate_current_batch(reference)
    results = compute_drift(reference, current, settings)
    flagged = {r.feature for r in results if r.drifted}
    assert "monthly_charges" in flagged


def test_no_drift_when_distributions_match(small_df, settings):
    results = compute_drift(small_df, small_df.copy(), settings)
    assert all(not r.drifted for r in results)
