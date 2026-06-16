"""End-to-end pipeline entrypoint: generate data -> train -> report.

Exposed as the ``churn-pipeline`` console script (see pyproject.toml).
"""

from __future__ import annotations

import argparse

from churn.config import get_settings
from churn.data.generate import write_dataset
from churn.models.train import train


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full churn training pipeline.")
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    parser.add_argument("--no-mlflow", action="store_true", help="Skip MLflow logging")
    args = parser.parse_args()

    settings = get_settings(args.config)
    print("[1/2] Generating synthetic dataset ...")
    write_dataset(settings)
    print("[2/2] Training model ...")
    bundle, path = train(settings, log_to_mlflow=not args.no_mlflow)

    test = bundle["metrics"]["test"]
    print(f"\nDone. Model -> {path}")
    print("Test metrics: " + ", ".join(f"{k}={v:.4f}" for k, v in test.items()))


if __name__ == "__main__":
    main()
