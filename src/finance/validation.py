"""Schema normalization (D1) and accounting cross-check reconciliation (D2)."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

from src.utils.numbers import normalize_to_inr_crore, parse_indian_number


class RawFieldRecord(BaseModel):
    """Raw extracted financial field before INR crore normalization."""

    firm_id: str
    field_name: str
    raw_value: str
    raw_unit: str
    fy: str = "FY25"
    scope: Literal["consolidated", "standalone"] = "consolidated"


class NormalizedFieldRecord(BaseModel):
    """Normalized field enforced to INR crore with explicit FY and scope tags."""

    firm_id: str
    field_name: str
    value_inr_crore: Optional[float]
    unit: Literal["INR_crore"] = "INR_crore"
    fy: str = Field(..., pattern=r"^FY\d{2}$")
    scope: Literal["consolidated", "standalone"]

    @classmethod
    def from_raw(cls, raw: RawFieldRecord) -> "NormalizedFieldRecord":
        parsed = parse_indian_number(raw.raw_value)
        norm_val = normalize_to_inr_crore(parsed, raw.raw_unit) if parsed is not None else None
        return cls(
            firm_id=raw.firm_id,
            field_name=raw.field_name,
            value_inr_crore=norm_val,
            unit="INR_crore",
            fy=raw.fy,
            scope=raw.scope,
        )


class ExtendedBalanceSheet(BaseModel):
    """Complete balance sheet + P&L snapshot for reconciliation and Altman Z''-score."""

    firm_id: str
    firm_name: str
    fy: str = "FY25"
    scope: Literal["consolidated", "standalone"] = "consolidated"
    unit: Literal["INR_crore"] = "INR_crore"

    revenue_from_operations: float = Field(..., ge=0)
    ebitda_operating: float
    depreciation: float = Field(..., ge=0)
    interest_expense: float = Field(..., ge=0)
    pbt: float
    other_income: float = 0.0

    current_assets: float = Field(..., ge=0)
    current_liabilities: float = Field(..., gt=0)
    cash_and_equivalents: float = Field(..., ge=0)
    total_assets: float = Field(..., gt=0)
    total_liabilities: float = Field(..., gt=0)
    net_worth: float = Field(..., gt=0)
    retained_earnings: float

    segment_revenues: Optional[dict[str, float]] = None

    @model_validator(mode="after")
    def _check_cash_le_current_assets(self) -> "ExtendedBalanceSheet":
        if self.cash_and_equivalents > self.current_assets:
            raise ValueError(
                f"{self.firm_id}: Cash ({self.cash_and_equivalents}) cannot exceed "
                f"Current Assets ({self.current_assets})."
            )
        return self


class ReconciliationResult(BaseModel):
    """Structured reconciliation outcome with confidence flag and rejection reasons."""

    firm_id: str
    passed: bool
    confidence: Literal["HIGH", "MEDIUM", "REJECTED"]
    checks: dict[str, bool]
    errors: list[str]
    warnings: list[str]


def validate_and_reconcile(
    stmt: ExtendedBalanceSheet,
    bs_tolerance_pct: float = 0.02,
    ebitda_tolerance_pct: float = 0.05,
    segment_tolerance_pct: float = 0.01,
) -> ReconciliationResult:
    """Run accounting cross-checks: Balance Sheet balance, EBITDA reconciliation, and segment sum."""
    errors: list[str] = []
    warnings: list[str] = []
    checks: dict[str, bool] = {}

    # 1. Balance sheet identity: Total Assets == Net Worth + Total Liabilities
    rhs = stmt.net_worth + stmt.total_liabilities
    bs_diff_pct = abs(stmt.total_assets - rhs) / stmt.total_assets
    bs_ok = bs_diff_pct <= bs_tolerance_pct
    checks["balance_sheet_balances"] = bs_ok
    if not bs_ok:
        errors.append(
            f"Balance sheet imbalance for {stmt.firm_id}: Total Assets ({stmt.total_assets:.2f}) "
            f"!= Net Worth + Liabilities ({rhs:.2f}), diff={bs_diff_pct:.2%}"
        )

    # 2. P&L sanity & EBITDA cross-check: EBITDA + Other Income ~ PBT + Interest + Depreciation
    if stmt.ebitda_operating > stmt.revenue_from_operations:
        checks["ebitda_le_revenue"] = False
        errors.append(
            f"Operating EBITDA ({stmt.ebitda_operating:.2f}) exceeds Revenue ({stmt.revenue_from_operations:.2f})"
        )
    else:
        checks["ebitda_le_revenue"] = True

    ebitda_top = stmt.ebitda_operating + stmt.other_income
    ebitda_bottom = stmt.pbt + stmt.interest_expense + stmt.depreciation
    denom = max(abs(ebitda_top), abs(ebitda_bottom), 1.0)
    ebitda_diff_pct = abs(ebitda_top - ebitda_bottom) / denom
    ebitda_ok = ebitda_diff_pct <= ebitda_tolerance_pct
    checks["ebitda_reconciles"] = ebitda_ok
    if not ebitda_ok:
        errors.append(
            f"EBITDA mismatch for {stmt.firm_id}: top-down ({ebitda_top:.2f}) vs "
            f"bottom-up PBT+Int+Depr ({ebitda_bottom:.2f}), diff={ebitda_diff_pct:.2%}"
        )

    # 3. Segment sum cross-check (if provided)
    if stmt.segment_revenues is not None:
        seg_sum = sum(stmt.segment_revenues.values())
        seg_diff = abs(seg_sum - stmt.revenue_from_operations) / max(stmt.revenue_from_operations, 1.0)
        seg_ok = seg_diff <= segment_tolerance_pct
        checks["segment_sum_matches_revenue"] = seg_ok
        if not seg_ok:
            errors.append(
                f"Segment revenue sum ({seg_sum:.2f}) != Total Revenue ({stmt.revenue_from_operations:.2f})"
            )

    # 4. Retained earnings <= Net worth sanity warning
    if stmt.retained_earnings > stmt.net_worth * 1.05:
        warnings.append("Retained earnings exceeds net worth by >5%; verify share capital / NCI.")

    passed = len(errors) == 0
    confidence: Literal["HIGH", "MEDIUM", "REJECTED"] = (
        "REJECTED" if not passed else ("MEDIUM" if warnings else "HIGH")
    )
    return ReconciliationResult(
        firm_id=stmt.firm_id,
        passed=passed,
        confidence=confidence,
        checks=checks,
        errors=errors,
        warnings=warnings,
    )
