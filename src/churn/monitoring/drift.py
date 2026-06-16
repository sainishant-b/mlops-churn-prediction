"""Data drift detection using PSI and statistical tests.

No heavyweight dependency: drift is computed with numpy/scipy so it runs in CI
without API keys or external services. Numeric features use the Population
Stability Index (PSI) plus a two-sample Kolmogorov-Smirnov test; categorical
features use a categorical PSI plus a chi-square test of independence.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

from churn.config import Settings, get_settings


@dataclass
class FeatureDrift:
    feature: str
    kind: str  # "numeric" | "categorical"
    psi: float
    statistic: float
    p_value: float
    drifted: bool


def population_stability_index(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """PSI for a numeric feature using quantile bins from the expected sample."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    quantiles = np.linspace(0, 1, bins + 1)
    cuts = np.unique(np.quantile(expected, quantiles))
    if cuts.size < 2:
        return 0.0
    cuts[0], cuts[-1] = -np.inf, np.inf
    e_counts = np.histogram(expected, bins=cuts)[0]
    a_counts = np.histogram(actual, bins=cuts)[0]
    e_perc = np.clip(e_counts / max(e_counts.sum(), 1), 1e-6, None)
    a_perc = np.clip(a_counts / max(a_counts.sum(), 1), 1e-6, None)
    return float(np.sum((a_perc - e_perc) * np.log(a_perc / e_perc)))


def categorical_psi(expected: pd.Series, actual: pd.Series) -> float:
    """PSI for a categorical feature over the union of categories."""
    categories = sorted(set(expected.unique()) | set(actual.unique()))
    e_freq = expected.value_counts(normalize=True)
    a_freq = actual.value_counts(normalize=True)
    e_perc = np.clip(np.array([e_freq.get(c, 0.0) for c in categories]), 1e-6, None)
    a_perc = np.clip(np.array([a_freq.get(c, 0.0) for c in categories]), 1e-6, None)
    return float(np.sum((a_perc - e_perc) * np.log(a_perc / e_perc)))


def compute_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    settings: Settings | None = None,
) -> list[FeatureDrift]:
    """Compute per-feature drift between a reference and current dataset."""
    settings = settings or get_settings()
    threshold = settings.monitoring.drift_threshold
    alpha = settings.monitoring.ks_alpha
    results: list[FeatureDrift] = []

    for col in settings.features.numeric:
        psi = population_stability_index(reference[col].to_numpy(), current[col].to_numpy())
        ks = ks_2samp(reference[col].to_numpy(), current[col].to_numpy())
        results.append(
            FeatureDrift(
                feature=col,
                kind="numeric",
                psi=round(psi, 4),
                statistic=round(float(ks.statistic), 4),
                p_value=round(float(ks.pvalue), 6),
                drifted=bool(psi > threshold or ks.pvalue < alpha),
            )
        )

    for col in settings.features.categorical:
        psi = categorical_psi(reference[col], current[col])
        contingency = pd.crosstab(
            pd.concat([reference[col], current[col]]),
            ["ref"] * len(reference) + ["cur"] * len(current),
        )
        try:
            chi2, p_value, *_ = chi2_contingency(contingency)
        except ValueError:
            chi2, p_value = 0.0, 1.0
        results.append(
            FeatureDrift(
                feature=col,
                kind="categorical",
                psi=round(psi, 4),
                statistic=round(float(chi2), 4),
                p_value=round(float(p_value), 6),
                drifted=bool(psi > threshold or p_value < alpha),
            )
        )

    return results


def drift_summary(results: list[FeatureDrift]) -> dict:
    drifted = [r.feature for r in results if r.drifted]
    return {
        "n_features": len(results),
        "n_drifted": len(drifted),
        "drifted_features": drifted,
        "any_drift": bool(drifted),
        "features": [asdict(r) for r in results],
    }


def render_html_report(summary: dict, path: Path) -> Path:
    """Write a minimal standalone HTML drift report."""
    rows = "".join(
        f"<tr class='{'drift' if f['drifted'] else 'ok'}'>"
        f"<td>{f['feature']}</td><td>{f['kind']}</td><td>{f['psi']}</td>"
        f"<td>{f['statistic']}</td><td>{f['p_value']}</td>"
        f"<td>{'⚠ DRIFT' if f['drifted'] else 'ok'}</td></tr>"
        for f in summary["features"]
    )
    html = f"""<!doctype html><html><head><meta charset='utf-8'>
<title>Drift Report</title>
<style>
body{{font-family:system-ui,Arial,sans-serif;margin:2rem;color:#1a1a1a}}
table{{border-collapse:collapse;width:100%}}
th,td{{border:1px solid #ddd;padding:.5rem;text-align:left}}
th{{background:#f4f4f4}} .drift{{background:#fde8e8}} .ok{{background:#eafaf1}}
.summary{{padding:1rem;background:#f4f4f4;border-radius:8px;margin-bottom:1rem}}
</style></head><body>
<h1>Data Drift Report</h1>
<div class='summary'><b>Features:</b> {summary['n_features']} &nbsp;
<b>Drifted:</b> {summary['n_drifted']} &nbsp;
<b>Status:</b> {'⚠ DRIFT DETECTED' if summary['any_drift'] else '✅ stable'}</div>
<table><thead><tr><th>Feature</th><th>Kind</th><th>PSI</th>
<th>Statistic</th><th>p-value</th><th>Status</th></tr></thead>
<tbody>{rows}</tbody></table></body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path


def _simulate_current_batch(reference: pd.DataFrame, seed: int = 7) -> pd.DataFrame:
    """Create a deliberately shifted batch to demonstrate drift detection."""
    rng = np.random.default_rng(seed)
    cur = reference.copy()
    cur["monthly_charges"] = (cur["monthly_charges"] * rng.normal(1.25, 0.05, len(cur))).round(2)
    cur["num_support_tickets"] = cur["num_support_tickets"] + rng.integers(0, 3, len(cur))
    # shift contract mix toward month-to-month
    flip = rng.random(len(cur)) < 0.35
    cur.loc[flip, "contract"] = "Month-to-month"
    return cur


def main() -> None:
    parser = argparse.ArgumentParser(description="Run data drift report.")
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--current",
        default=None,
        help="CSV of current data; if omitted a shifted batch is simulated.",
    )
    args = parser.parse_args()
    settings = get_settings(args.config)

    reference = pd.read_csv(settings.path(settings.data.reference_path))
    current = pd.read_csv(args.current) if args.current else _simulate_current_batch(reference)

    results = compute_drift(reference, current, settings)
    summary = drift_summary(results)
    report_path = render_html_report(summary, settings.path(settings.monitoring.report_path))

    print(json.dumps({k: v for k, v in summary.items() if k != "features"}, indent=2))
    print(f"HTML report -> {report_path}")


if __name__ == "__main__":
    main()
