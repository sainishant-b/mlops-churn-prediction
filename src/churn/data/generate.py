"""Synthetic churn dataset generator.

Produces a realistic, fully reproducible Telco-style churn dataset with NO
external download and NO API key. Churn is sampled from a logistic model of the
features so the signal is learnable but noisy, mimicking a real problem.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from churn.config import Settings, get_settings

CONTRACTS = ["Month-to-month", "One year", "Two year"]
PAYMENT_METHODS = ["Electronic check", "Mailed check", "Bank transfer", "Credit card"]
INTERNET = ["DSL", "Fiber optic", "No"]
YES_NO = ["Yes", "No"]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _calibrate_intercept(logit: np.ndarray, target_rate: float, iters: int = 60) -> float:
    """Find the intercept shift so that mean(sigmoid(logit + shift)) == target_rate.

    Matching the *mean probability* (not the mean logit) is required because the
    sigmoid is nonlinear — a plain logit shift would bias the realized rate.
    Solved by bisection.
    """
    lo, hi = -25.0, 25.0
    for _ in range(iters):
        mid = (lo + hi) / 2
        if _sigmoid(logit + mid).mean() < target_rate:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def generate_dataframe(n_samples: int, churn_rate: float, seed: int) -> pd.DataFrame:
    """Generate a synthetic churn DataFrame.

    The target ``churn`` is drawn from a logistic model whose intercept is
    calibrated so the realized churn rate is close to ``churn_rate``.
    """
    rng = np.random.default_rng(seed)

    tenure = rng.integers(0, 73, size=n_samples)
    monthly_charges = np.round(rng.normal(70, 30, size=n_samples).clip(18, 130), 2)
    # total charges roughly tenure * monthly with noise; new customers => low totals
    total_charges = np.round(
        (tenure * monthly_charges) * rng.normal(1.0, 0.05, size=n_samples).clip(0.7, 1.3), 2
    )
    support_tickets = rng.poisson(1.2, size=n_samples)

    contract = rng.choice(CONTRACTS, size=n_samples, p=[0.55, 0.25, 0.20])
    payment = rng.choice(PAYMENT_METHODS, size=n_samples, p=[0.35, 0.20, 0.22, 0.23])
    internet = rng.choice(INTERNET, size=n_samples, p=[0.40, 0.45, 0.15])
    dependents = rng.choice(YES_NO, size=n_samples, p=[0.30, 0.70])

    # Latent churn propensity (higher => more likely to churn).
    logit = (
        -0.9
        + 1.4 * (contract == "Month-to-month")
        - 0.8 * (contract == "Two year")
        + 0.9 * (payment == "Electronic check")
        + 0.6 * (internet == "Fiber optic")
        - 0.5 * (dependents == "Yes")
        + 0.35 * (support_tickets - support_tickets.mean())
        - 0.025 * (tenure - tenure.mean())
        + 0.012 * (monthly_charges - monthly_charges.mean())
    )

    # Calibrate the intercept so the realized churn rate ≈ churn_rate.
    shift = _calibrate_intercept(logit, churn_rate)
    prob = _sigmoid(logit + shift)
    churn = rng.binomial(1, prob)

    return pd.DataFrame(
        {
            "customer_id": [f"C{1000000 + i}" for i in range(n_samples)],
            "tenure_months": tenure,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "num_support_tickets": support_tickets,
            "contract": contract,
            "payment_method": payment,
            "internet_service": internet,
            "has_dependents": dependents,
            "churn": churn.astype(int),
        }
    )


def write_dataset(settings: Settings | None = None) -> Path:
    """Generate the raw dataset and a reference slice for drift monitoring."""
    settings = settings or get_settings()
    df = generate_dataframe(
        n_samples=settings.data.n_samples,
        churn_rate=settings.data.churn_rate,
        seed=settings.seed,
    )

    raw_path = settings.path(settings.data.raw_path)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(raw_path, index=False)

    # Reference slice = a random 20% sample, used as the baseline for drift checks.
    ref = df.sample(frac=0.2, random_state=settings.seed)
    ref_path = settings.path(settings.data.reference_path)
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    ref.to_csv(ref_path, index=False)

    return raw_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic churn dataset.")
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    args = parser.parse_args()
    settings = get_settings(args.config)
    path = write_dataset(settings)
    df = pd.read_csv(path)
    rate = df["churn"].mean()
    print(f"Wrote {len(df):,} rows to {path} (churn rate={rate:.3f})")


if __name__ == "__main__":
    main()
