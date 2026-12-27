"""Gold set accuracy, silent vs loud error taxonomy, and Cohen's kappa (Proof Task D3)."""

from __future__ import annotations

from typing import Literal, Optional

import pandas as pd
from pydantic import BaseModel
from sklearn.metrics import cohen_kappa_score

ErrorCategory = Literal["ok", "unit", "scope", "year", "missing", "magnitude"]


class GoldComparisonRecord(BaseModel):
    """Single gold vs predicted extraction comparison item."""

    item_id: str
    firm_id: str
    field_name: str
    gold_value: float
    gold_unit: str = "INR_crore"
    gold_scope: str = "consolidated"
    gold_fy: str = "FY25"

    pred_value: Optional[float]
    pred_unit: str = "INR_crore"
    pred_scope: str = "consolidated"
    pred_fy: str = "FY25"

    annotator_a: ErrorCategory
    annotator_b: ErrorCategory


def classify_prediction_error(
    rec: GoldComparisonRecord,
    rel_tol: float = 0.01,
    abs_tol: float = 0.5,
) -> tuple[ErrorCategory, Literal["none", "silent", "loud"]]:
    """Classify an extraction output into ok / unit / scope / year / missing / magnitude."""
    if rec.pred_value is None:
        return "missing", "loud"
    if rec.pred_scope != rec.gold_scope:
        return "scope", "silent"
    if rec.pred_fy != rec.gold_fy:
        return "year", "silent"
    if rec.pred_unit != rec.gold_unit:
        return "unit", "silent"

    diff = abs(rec.pred_value - rec.gold_value)
    allowed = max(abs_tol, rel_tol * abs(rec.gold_value))
    if diff <= allowed:
        return "ok", "none"

    # Detect common 100x (lakh->crore) or 10x (million->crore) unit slips
    ratio = rec.pred_value / rec.gold_value if rec.gold_value != 0 else 0.0
    if any(abs(ratio - factor) < 0.05 for factor in (10.0, 100.0, 0.1, 0.01)):
        return "unit", "silent"
    return "magnitude", "silent"


def evaluate_error_taxonomy(records: list[GoldComparisonRecord]) -> tuple[pd.DataFrame, dict[str, float]]:
    """Evaluate 20+ predictions against gold, producing an error table and Cohen's kappa."""
    rows = []
    ann_a = []
    ann_b = []

    for rec in records:
        category, severity = classify_prediction_error(rec)
        rows.append(
            {
                "item_id": rec.item_id,
                "firm_id": rec.firm_id,
                "field_name": rec.field_name,
                "gold_value": rec.gold_value,
                "pred_value": rec.pred_value,
                "category": category,
                "severity": severity,
                "annotator_a": rec.annotator_a,
                "annotator_b": rec.annotator_b,
            }
        )
        ann_a.append(rec.annotator_a)
        ann_b.append(rec.annotator_b)

    df = pd.DataFrame(rows)
    n = len(df)
    ok_count = int((df["category"] == "ok").sum())
    silent_count = int((df["severity"] == "silent").sum())
    loud_count = int((df["severity"] == "loud").sum())
    kappa = float(cohen_kappa_score(ann_a, ann_b))

    summary = {
        "total_items": float(n),
        "field_accuracy": round(ok_count / n, 4) if n else 0.0,
        "silent_error_rate": round(silent_count / n, 4) if n else 0.0,
        "loud_error_rate": round(loud_count / n, 4) if n else 0.0,
        "cohens_kappa": round(kappa, 4),
    }
    return df, summary
