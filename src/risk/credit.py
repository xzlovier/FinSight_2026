"""Credit risk (Altman Z''-score emerging market variant) and probability validation (E0 & A5)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel
from scipy import stats

from src.finance.validation import ExtendedBalanceSheet


class NormalSimulationBenchmark(BaseModel):
    """Proof Task E0: 10,000 normal draws vs theoretical 5th percentile."""

    n_paths: int
    seed: int
    sample_mean: float
    sample_std: float
    empirical_p05: float
    theoretical_p05: float
    abs_error: float


def simulate_normal_benchmark(n_paths: int = 10_000, seed: int = 42) -> NormalSimulationBenchmark:
    """Simulate `n_paths` standard normals and compare empirical 5th percentile to theory."""
    rng = np.random.default_rng(seed)
    draws = rng.standard_normal(n_paths)
    emp_p05 = float(np.percentile(draws, 5))
    theo_p05 = float(stats.norm.ppf(0.05))
    return NormalSimulationBenchmark(
        n_paths=n_paths,
        seed=seed,
        sample_mean=round(float(np.mean(draws)), 4),
        sample_std=round(float(np.std(draws, ddof=1)), 4),
        empirical_p05=round(emp_p05, 4),
        theoretical_p05=round(theo_p05, 4),
        abs_error=round(abs(emp_p05 - theo_p05), 4),
    )


# Altman Emerging-Market Z''-score bond rating equivalent cutoffs (Altman, 2005)
_EM_RATING_CUTOFFS: list[tuple[float, str]] = [
    (8.15, "AAA"),
    (7.60, "AA+"),
    (7.30, "AA"),
    (7.00, "AA-"),
    (6.85, "A+"),
    (6.65, "A"),
    (6.40, "A-"),
    (6.25, "BBB+"),
    (5.85, "BBB"),
    (5.65, "BBB-"),
    (5.25, "BB+"),
    (4.95, "BB"),
    (4.75, "BB-"),
    (4.50, "B+"),
    (4.15, "B"),
    (3.75, "B-"),
    (3.20, "CCC+"),
    (2.50, "CCC"),
    (1.75, "CCC-"),
]


def map_z_double_prime_to_rating(z_score: float) -> tuple[str, str]:
    """Map Altman Z''-score to EM bond rating equivalent and distress zone."""
    rating = "D"
    for cutoff, label in _EM_RATING_CUTOFFS:
        if z_score > cutoff:
            rating = label
            break

    if z_score > 5.85:
        zone = "Safe"
    elif z_score >= 4.15:
        zone = "Grey"
    else:
        zone = "Distress"
    return rating, zone


def compute_altman_z_double_prime(
    stmt: ExtendedBalanceSheet,
    disclosed_rating: str = "",
) -> dict[str, float | str]:
    """Compute Altman Z''-score (Emerging-Market variant) for one firm-year.

    Formula:
        Z'' = 3.25 + 6.56 * X1 + 3.26 * X2 + 6.72 * X3 + 1.05 * X4
    where:
        X1 = Working Capital / Total Assets
        X2 = Retained Earnings / Total Assets
        X3 = EBIT / Total Assets
        X4 = Book Value of Equity (Net Worth) / Total Liabilities
    """
    working_capital = stmt.current_assets - stmt.current_liabilities
    ebit = stmt.ebitda_operating - stmt.depreciation

    x1 = working_capital / stmt.total_assets
    x2 = stmt.retained_earnings / stmt.total_assets
    x3 = ebit / stmt.total_assets
    x4 = stmt.net_worth / stmt.total_liabilities

    z_score = 3.25 + (6.56 * x1) + (3.26 * x2) + (6.72 * x3) + (1.05 * x4)
    implied_rating, zone = map_z_double_prime_to_rating(z_score)

    return {
        "firm_id": stmt.firm_id,
        "firm_name": stmt.firm_name,
        "fy": stmt.fy,
        "scope": stmt.scope,
        "x1_wc_ta": round(x1, 4),
        "x2_re_ta": round(x2, 4),
        "x3_ebit_ta": round(x3, 4),
        "x4_eq_tl": round(x4, 4),
        "z_double_prime": round(z_score, 2),
        "z_zone": zone,
        "z_implied_rating": implied_rating,
        "disclosed_rating": disclosed_rating,
    }


def build_credit_table(
    statements: list[ExtendedBalanceSheet],
    disclosed_ratings: dict[str, str],
) -> pd.DataFrame:
    """Compute Z''-score credit comparison table across all firms."""
    rows = [
        compute_altman_z_double_prime(stmt, disclosed_rating=disclosed_ratings.get(stmt.firm_id, ""))
        for stmt in statements
    ]
    return pd.DataFrame(rows)
