"""Commodity feedstock and USD/INR FX EBITDA sensitivity grids (Proof Task E4)."""

from __future__ import annotations

import pandas as pd

from src.ingestion.firms import FY25_CONSOLIDATED_FINANCIALS
from src.risk.monte_carlo import FIRM_RISK_CALIBRATIONS

_FIN_MAP = {f.firm_id: f for f in FY25_CONSOLIDATED_FINANCIALS}


def compute_sensitivity_grid(
    firm_id: str,
    shocks: list[float] | None = None,
    pass_through_rates: list[float] | None = None,
) -> pd.DataFrame:
    """Compute EBITDA delta for +-10% and +-20% feedstock and FX shocks at 0%, 50%, 100% pass-through.

    Formula:
        EBITDA_change = -(exposed_cost * driver_share * shock * (1 - pass_through))
    """
    if firm_id not in _FIN_MAP or firm_id not in FIRM_RISK_CALIBRATIONS:
        raise ValueError(f"Unknown firm_id: {firm_id!r}")

    fin = _FIN_MAP[firm_id]
    cal = FIRM_RISK_CALIBRATIONS[firm_id]
    shock_list = shocks or [-0.20, -0.10, 0.10, 0.20]
    pt_list = pass_through_rates or [0.0, 0.50, 1.0]

    rows = []
    for driver, share in [("Feedstock", cal.feedstock_share), ("INR/USD FX", cal.import_share)]:
        for shock in shock_list:
            for pt in pt_list:
                delta_ebitda = -(cal.exposed_cost_crore * share * shock * (1.0 - pt))
                new_ebitda = fin.ebitda_reported + delta_ebitda
                pct_change = (delta_ebitda / fin.ebitda_reported) * 100.0
                rows.append(
                    {
                        "firm_id": firm_id,
                        "driver": driver,
                        "shock_pct": round(shock * 100.0, 1),
                        "pass_through_pct": round(pt * 100.0, 1),
                        "base_ebitda_crore": fin.ebitda_reported,
                        "ebitda_delta_crore": round(delta_ebitda, 2),
                        "new_ebitda_crore": round(new_ebitda, 2),
                        "ebitda_pct_change": round(pct_change, 2),
                    }
                )
    return pd.DataFrame(rows)
