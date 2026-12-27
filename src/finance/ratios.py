"""Financial statement reconciliation and key ratio computation (INR crore)."""

from __future__ import annotations

from typing import Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field


class FirmFinancials(BaseModel):
    """Normalized three-statement metrics in INR crore with explicit scope tags."""

    firm_id: str
    firm_name: str
    ticker_nse: str
    bse_code: str
    fy: str = "FY25"
    scope: Literal["consolidated", "standalone"] = "consolidated"
    unit: Literal["INR_crore"] = "INR_crore"

    # Income Statement (P&L)
    revenue_from_operations: float = Field(..., gt=0)
    raw_material_cost: float = Field(..., ge=0)
    ebitda_reported: float
    depreciation: float = Field(..., ge=0)
    interest_expense: float = Field(..., ge=0)
    pbt: float
    pat: float

    # Balance Sheet
    total_debt: float = Field(..., ge=0)
    cash_and_equivalents: float = Field(..., ge=0)
    net_worth: float = Field(..., gt=0)
    current_assets: float = Field(..., ge=0)
    current_liabilities: float = Field(..., gt=0)

    # Cash Flow Statement
    cfo: float
    capex: float = Field(..., ge=0)

    # Metadata & Credit
    credit_rating: str = ""
    rating_agency: str = ""
    source_note: str = ""

    @property
    def ebit_computed(self) -> float:
        """Operating EBIT derived as EBITDA - Depreciation & Amortisation."""
        return round(self.ebitda_reported - self.depreciation, 2)

    @property
    def ebitda_rebuilt_from_pbt(self) -> float:
        """Rebuilt EBITDA from bottom-up P&L: PBT + Interest + Depreciation."""
        return round(self.pbt + self.interest_expense + self.depreciation, 2)

    @property
    def net_debt(self) -> float:
        """Net Debt = Total Debt - Cash & Cash Equivalents."""
        return round(self.total_debt - self.cash_and_equivalents, 2)


def compute_key_ratios(fin: FirmFinancials) -> dict[str, Optional[float | str]]:
    """Compute the 7 core FinSight-Chem ratios and generate one-sentence interpretations."""
    ebitda_margin_pct = round((fin.ebitda_reported / fin.revenue_from_operations) * 100.0, 2)
    ebit = fin.ebit_computed
    capital_employed = fin.net_worth + fin.total_debt
    roce_pct = round((ebit / capital_employed) * 100.0, 2)
    nd_to_ebitda = round(fin.net_debt / fin.ebitda_reported, 2) if fin.ebitda_reported > 0 else None
    interest_cover = round(ebit / fin.interest_expense, 2) if fin.interest_expense > 0 else None
    current_ratio = round(fin.current_assets / fin.current_liabilities, 2)
    capex_to_ocf = round(fin.capex / fin.cfo, 2) if fin.cfo > 0 else None
    rm_pct_sales = round((fin.raw_material_cost / fin.revenue_from_operations) * 100.0, 2)

    return {
        "firm_id": fin.firm_id,
        "firm_name": fin.firm_name,
        "fy": fin.fy,
        "scope": fin.scope,
        "unit": fin.unit,
        "ebit_crore": ebit,
        "net_debt_crore": fin.net_debt,
        "ebitda_margin_pct": ebitda_margin_pct,
        "roce_pct": roce_pct,
        "nd_to_ebitda": nd_to_ebitda,
        "interest_cover_x": interest_cover,
        "current_ratio_x": current_ratio,
        "capex_to_ocf_x": capex_to_ocf,
        "raw_material_pct_sales": rm_pct_sales,
        "credit_rating": f"{fin.rating_agency} {fin.credit_rating}".strip(),
        "interpretation": _summarize_ratios(
            fin.firm_name,
            ebitda_margin_pct,
            roce_pct,
            nd_to_ebitda,
            interest_cover,
            current_ratio,
            capex_to_ocf,
            rm_pct_sales,
        ),
    }


def _summarize_ratios(
    firm_name: str,
    ebitda_margin: float,
    roce: float,
    nd_ebitda: Optional[float],
    icr: Optional[float],
    current_ratio: float,
    capex_ocf: Optional[float],
    rm_pct: float,
) -> str:
    """Return a concise interpretation covering margin, leverage, liquidity, and capex intensity."""
    leverage_desc = (
        "net-cash balance sheet"
        if nd_ebitda is not None and nd_ebitda < 0
        else f"ND/EBITDA of {nd_ebitda:.2f}x"
        if nd_ebitda is not None
        else "N/A leverage"
    )
    icr_str = f"{icr:.1f}x" if icr is not None else "N/A"
    capex_str = f"{capex_ocf:.2f}x" if capex_ocf is not None else "N/A"
    return (
        f"{firm_name} generated a {ebitda_margin:.1f}% EBITDA margin and {roce:.1f}% ROCE "
        f"with raw materials at {rm_pct:.1f}% of sales; balance sheet shows a {leverage_desc}, "
        f"{icr_str} interest cover, {current_ratio:.2f}x current ratio, and {capex_str} capex/OCF."
    )


def build_ratios_dataframe(firms: list[FirmFinancials]) -> pd.DataFrame:
    """Compute ratios for a list of FirmFinancials records and return a DataFrame."""
    rows = [compute_key_ratios(firm) for firm in firms]
    return pd.DataFrame(rows)
