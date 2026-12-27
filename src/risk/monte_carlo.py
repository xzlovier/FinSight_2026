"""Monte Carlo EBITDA simulation, convergence checks, and VaR / CVaR engine (Proof Tasks E2 & E3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel

from src.ingestion.firms import FY25_CONSOLIDATED_FINANCIALS


class FirmRiskCalibration(BaseModel):
    """Feedstock & FX exposure parameters calibrated per chemical firm."""

    firm_id: str
    exposed_cost_crore: float
    feedstock_share: float
    import_share: float
    pass_through: float
    feedstock_vol: float
    fx_vol: float
    corr_fx_comm: float = 0.30
    note: str = ""


_FIN_MAP = {f.firm_id: f for f in FY25_CONSOLIDATED_FINANCIALS}

FIRM_RISK_CALIBRATIONS: dict[str, FirmRiskCalibration] = {
    "DEEPAKNTR": FirmRiskCalibration(
        firm_id="DEEPAKNTR",
        exposed_cost_crore=_FIN_MAP["DEEPAKNTR"].raw_material_cost,
        feedstock_share=0.72,
        import_share=0.40,
        pass_through=0.45,
        feedstock_vol=0.16,
        fx_vol=0.045,
        corr_fx_comm=0.35,
        note="Phenolics/cumene/benzene heavy; formula-linked pass-through with ~1Q lag",
    ),
    "GNFC": FirmRiskCalibration(
        firm_id="GNFC",
        exposed_cost_crore=_FIN_MAP["GNFC"].raw_material_cost,
        feedstock_share=0.75,
        import_share=0.45,
        pass_through=0.35,
        feedstock_vol=0.18,
        fx_vol=0.045,
        corr_fx_comm=0.30,
        note="TDI-toluene spread & LNG volatility; partial subsidy/import-parity cushion",
    ),
    "SRF": FirmRiskCalibration(
        firm_id="SRF",
        exposed_cost_crore=_FIN_MAP["SRF"].raw_material_cost,
        feedstock_share=0.65,
        import_share=0.40,
        pass_through=0.70,
        feedstock_vol=0.14,
        fx_vol=0.045,
        corr_fx_comm=0.25,
        note="Strong contractual pass-through in specialty chemicals & captive AHF integration",
    ),
    "AARTIIND": FirmRiskCalibration(
        firm_id="AARTIIND",
        exposed_cost_crore=_FIN_MAP["AARTIIND"].raw_material_cost,
        feedstock_share=0.78,
        import_share=0.25,
        pass_through=0.72,
        feedstock_vol=0.15,
        fx_vol=0.045,
        corr_fx_comm=0.30,
        note="High benzene share but monthly/quarterly pass-through contracts limit net hit",
    ),
    "TATACHEM": FirmRiskCalibration(
        firm_id="TATACHEM",
        # Soda ash carries major thermal energy/coke/freight exposure beyond raw materials line
        exposed_cost_crore=round(_FIN_MAP["TATACHEM"].raw_material_cost * 1.65, 1),
        feedstock_share=0.60,
        import_share=0.35,
        pass_through=0.35,
        feedstock_vol=0.15,
        fx_vol=0.045,
        corr_fx_comm=0.25,
        note="Includes energy/coke/freight exposure; Chinese soda ash supply caps pass-through",
    ),
}


class MonteCarloRiskResult(BaseModel):
    """Summary statistics, VaR/CVaR, and path convergence diagnostics."""

    firm_id: str
    firm_name: str
    n_paths: int
    seed: int
    confidence_level: float
    base_ebitda_crore: float
    mean_sim_ebitda_crore: float
    std_sim_ebitda_crore: float
    p05_ebitda_crore: float
    var_95_loss_crore: float
    cvar_95_loss_crore: float
    var_pct_of_ebitda: float
    cvar_ge_var: bool
    prob_ebitda_drop_20pct: float


def simulate_ebitda_paths(
    firm_id: str,
    n_paths: int = 10_000,
    seed: int = 42,
    pass_through_override: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Simulate correlated feedstock and FX shocks on EBITDA.

    Returns (simulated_ebitda_array, losses_array, base_ebitda).
    """
    if firm_id not in _FIN_MAP or firm_id not in FIRM_RISK_CALIBRATIONS:
        raise ValueError(f"Unknown firm_id: {firm_id!r}")

    fin = _FIN_MAP[firm_id]
    cal = FIRM_RISK_CALIBRATIONS[firm_id]
    pt = cal.pass_through if pass_through_override is None else pass_through_override

    rng = np.random.default_rng(seed)
    z1 = rng.standard_normal(n_paths)
    z2 = rng.standard_normal(n_paths)

    # Correlated bivariate normal shocks (Cholesky)
    rho = cal.corr_fx_comm
    comm_shock = cal.feedstock_vol * z1
    fx_shock = cal.fx_vol * (rho * z1 + np.sqrt(max(0.0, 1.0 - rho**2)) * z2)

    ebitda_impact = -cal.exposed_cost_crore * (1.0 - pt) * (
        cal.feedstock_share * comm_shock + cal.import_share * fx_shock
    )
    sim_ebitda = fin.ebitda_reported + ebitda_impact
    losses = fin.ebitda_reported - sim_ebitda
    return sim_ebitda, losses, fin.ebitda_reported


def compute_var_cvar(
    firm_id: str,
    n_paths: int = 10_000,
    seed: int = 42,
    confidence: float = 0.95,
    pass_through_override: float | None = None,
) -> MonteCarloRiskResult:
    """Run Monte Carlo EBITDA simulation and compute 95% VaR and CVaR."""
    fin = _FIN_MAP[firm_id]
    sim_ebitda, losses, base_ebitda = simulate_ebitda_paths(
        firm_id=firm_id,
        n_paths=n_paths,
        seed=seed,
        pass_through_override=pass_through_override,
    )
    pct = confidence * 100.0
    var_loss = float(np.percentile(losses, pct))
    tail_losses = losses[losses >= var_loss]
    cvar_loss = float(np.mean(tail_losses)) if len(tail_losses) > 0 else var_loss

    return MonteCarloRiskResult(
        firm_id=firm_id,
        firm_name=fin.firm_name,
        n_paths=n_paths,
        seed=seed,
        confidence_level=confidence,
        base_ebitda_crore=round(base_ebitda, 2),
        mean_sim_ebitda_crore=round(float(np.mean(sim_ebitda)), 2),
        std_sim_ebitda_crore=round(float(np.std(sim_ebitda, ddof=1)), 2),
        p05_ebitda_crore=round(float(np.percentile(sim_ebitda, 100.0 - pct)), 2),
        var_95_loss_crore=round(var_loss, 2),
        cvar_95_loss_crore=round(cvar_loss, 2),
        var_pct_of_ebitda=round((var_loss / base_ebitda) * 100.0, 2),
        cvar_ge_var=cvar_loss >= var_loss - 1e-9,
        prob_ebitda_drop_20pct=round(float(np.mean(sim_ebitda < 0.80 * base_ebitda)), 4),
    )


def check_mc_convergence(
    firm_id: str,
    path_counts: list[int] | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Evaluate how 95% VaR and CVaR stabilize as Monte Carlo path count N grows."""
    counts = path_counts or [500, 1000, 2500, 5000, 10000]
    rows = []
    for n in counts:
        res = compute_var_cvar(firm_id=firm_id, n_paths=n, seed=seed)
        rows.append(
            {
                "firm_id": firm_id,
                "n_paths": n,
                "var_95_loss_crore": res.var_95_loss_crore,
                "cvar_95_loss_crore": res.cvar_95_loss_crore,
                "mean_sim_ebitda_crore": res.mean_sim_ebitda_crore,
            }
        )
    return pd.DataFrame(rows)


def build_all_firms_mc_summary(n_paths: int = 10_000, seed: int = 42) -> pd.DataFrame:
    """Run Monte Carlo VaR/CVaR across all 5 chemical firms."""
    rows = [compute_var_cvar(fid, n_paths=n_paths, seed=seed).model_dump() for fid in FIRM_RISK_CALIBRATIONS]
    return pd.DataFrame(rows)
