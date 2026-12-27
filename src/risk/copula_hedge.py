"""Stretch Risk Analytics: Gaussian vs Student-t Copula tail loss (E5) and MVHR hedging (E6)."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel
from scipy import stats


class CopulaTailComparison(BaseModel):
    """Proof Task E5: 99% joint tail loss comparing Gaussian vs Student-t copula."""

    n_paths: int
    correlation: float
    t_df: int
    gaussian_99_joint_loss_crore: float
    t_copula_99_joint_loss_crore: float
    tail_amplification_ratio: float
    joint_extreme_exceedance_prob_gaussian: float
    joint_extreme_exceedance_prob_t: float


def compare_gaussian_vs_t_copula(
    exposed_cost_crore: float = 5000.0,
    comm_vol: float = 0.16,
    fx_vol: float = 0.045,
    rho: float = 0.35,
    t_df: int = 4,
    n_paths: int = 25_000,
    seed: int = 42,
) -> CopulaTailComparison:
    """Compare 99% joint commodity + FX loss under Gaussian vs Student-t copula."""
    rng = np.random.default_rng(seed)

    # 1. Gaussian copula draws (unit normal -> uniform via Phi)
    z1 = rng.standard_normal(n_paths)
    z2 = rng.standard_normal(n_paths)
    g1 = z1
    g2 = rho * z1 + np.sqrt(1.0 - rho**2) * z2
    u_gauss_1 = stats.norm.cdf(g1)
    u_gauss_2 = stats.norm.cdf(g2)

    # 2. Student-t copula draws (correlated normal divided by sqrt(chi2 / df) -> uniform via t.cdf)
    chi2_draws = rng.chisquare(t_df, size=n_paths)
    scale = np.sqrt(t_df / chi2_draws)
    t1 = g1 * scale
    t2 = g2 * scale
    u_t_1 = stats.t.cdf(t1, df=t_df)
    u_t_2 = stats.t.cdf(t2, df=t_df)

    # Map both copulas to identical normal marginals (cost shock in INR crore)
    def _loss_from_uniforms(u_comm: np.ndarray, u_fx: np.ndarray) -> tuple[np.ndarray, float]:
        r_comm = stats.norm.ppf(np.clip(u_comm, 1e-6, 1 - 1e-6)) * comm_vol
        r_fx = stats.norm.ppf(np.clip(u_fx, 1e-6, 1 - 1e-6)) * fx_vol
        joint_loss = exposed_cost_crore * (0.70 * r_comm + 0.35 * r_fx)
        # Joint tail exceedance: both marginals above 98th percentile simultaneously
        joint_prob = float(np.mean((u_comm > 0.98) & (u_fx > 0.98)))
        return joint_loss, joint_prob

    loss_g, p_joint_g = _loss_from_uniforms(u_gauss_1, u_gauss_2)
    loss_t, p_joint_t = _loss_from_uniforms(u_t_1, u_t_2)

    q99_g = float(np.percentile(loss_g, 99))
    q99_t = float(np.percentile(loss_t, 99))

    return CopulaTailComparison(
        n_paths=n_paths,
        correlation=rho,
        t_df=t_df,
        gaussian_99_joint_loss_crore=round(q99_g, 2),
        t_copula_99_joint_loss_crore=round(q99_t, 2),
        tail_amplification_ratio=round(q99_t / q99_g, 3) if q99_g > 0 else 1.0,
        joint_extreme_exceedance_prob_gaussian=round(p_joint_g, 5),
        joint_extreme_exceedance_prob_t=round(p_joint_t, 5),
    )


class HedgeRatioResult(BaseModel):
    """Proof Task E6: Minimum-variance hedge ratio h* = Cov(S, F) / Var(F) & variance reduction."""

    hedge_ratio_h_star: float
    correlation: float
    unhedged_variance: float
    hedged_variance: float
    variance_reduction_pct: float


def compute_min_variance_hedge_ratio(
    spot_returns: np.ndarray,
    futures_returns: np.ndarray,
) -> HedgeRatioResult:
    """Compute minimum-variance hedge ratio h* = Cov(S, F) / Var(F) and hedge effectiveness."""
    if len(spot_returns) != len(futures_returns) or len(spot_returns) < 2:
        raise ValueError("Return series must have equal length >= 2.")

    cov_sf = float(np.cov(spot_returns, futures_returns, ddof=1)[0, 1])
    var_f = float(np.var(futures_returns, ddof=1))
    var_s = float(np.var(spot_returns, ddof=1))
    corr = float(np.corrcoef(spot_returns, futures_returns)[0, 1])

    h_star = cov_sf / var_f if var_f > 0 else 0.0
    hedged_series = spot_returns - h_star * futures_returns
    var_hedged = float(np.var(hedged_series, ddof=1))
    var_red = ((var_s - var_hedged) / var_s) * 100.0 if var_s > 0 else 0.0

    return HedgeRatioResult(
        hedge_ratio_h_star=round(h_star, 4),
        correlation=round(corr, 4),
        unhedged_variance=round(var_s, 6),
        hedged_variance=round(var_hedged, 6),
        variance_reduction_pct=round(var_red, 2),
    )
