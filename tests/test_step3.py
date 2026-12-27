"""Unit tests for Step 3: D1 normalization, D2 reconciliation, D3 error taxonomy, E0 stats, A5 Z''-score."""

import unittest

from src.eval.error_taxonomy import evaluate_error_taxonomy
from src.finance.statements_fy25 import (
    EXTENDED_STATEMENTS_FY25,
    GOLD_ERROR_TAXONOMY_20,
    RAW_20_FIELDS_SAMPLE,
)
from src.finance.validation import NormalizedFieldRecord, validate_and_reconcile
from src.ingestion.firms import FIRMS_REGISTRY
from src.risk.credit import build_credit_table, simulate_normal_benchmark


class TestStep3ValidationAndCredit(unittest.TestCase):
    def test_d1_normalize_20_fields_to_crore(self) -> None:
        normalized = [NormalizedFieldRecord.from_raw(r) for r in RAW_20_FIELDS_SAMPLE]
        self.assertEqual(len(normalized), 20)
        for item in normalized:
            self.assertEqual(item.unit, "INR_crore")
            self.assertEqual(item.scope, "consolidated")
        # Check bracketed million conversion: (11,363.0) million == -1136.3 crore
        capex = next(x for x in normalized if x.firm_id == "DEEPAKNTR" and x.field_name == "capex")
        self.assertEqual(capex.value_inr_crore, -1136.3)

    def test_d2_reconcile_all_5_and_reject_planted_error(self) -> None:
        for stmt in EXTENDED_STATEMENTS_FY25:
            res = validate_and_reconcile(stmt)
            self.assertTrue(res.passed, f"{stmt.firm_id} failed reconciliation: {res.errors}")

        # Plant a deliberately wrong Balance Sheet value and EBITDA mismatch
        bad_bs = EXTENDED_STATEMENTS_FY25[0].model_copy(update={"total_assets": 9999.0})
        bad_res = validate_and_reconcile(bad_bs)
        self.assertFalse(bad_res.passed)
        self.assertEqual(bad_res.confidence, "REJECTED")
        self.assertTrue(any("Balance sheet imbalance" in e for e in bad_res.errors))

        # Plant a segment revenue mismatch
        bad_seg = EXTENDED_STATEMENTS_FY25[1].model_copy(
            update={"segment_revenues": {"Chemicals": 5000.0, "Fertilizers": 2000.0}}
        )
        seg_res = validate_and_reconcile(bad_seg)
        self.assertFalse(seg_res.passed)
        self.assertTrue(any("Segment revenue sum" in e for e in seg_res.errors))

    def test_d3_error_taxonomy_and_kappa(self) -> None:
        df, summary = evaluate_error_taxonomy(GOLD_ERROR_TAXONOMY_20)
        self.assertEqual(len(df), 20)
        self.assertGreater(summary["cohens_kappa"], 0.8)
        self.assertAlmostEqual(summary["field_accuracy"], 0.75, places=4)
        self.assertEqual(summary["loud_error_rate"], 0.05)

    def test_e0_normal_simulation_5th_percentile(self) -> None:
        res = simulate_normal_benchmark(n_paths=10_000, seed=42)
        self.assertLess(res.abs_error, 0.05)

    def test_a5_altman_z_double_prime_credit_table(self) -> None:
        ratings_map = {f.firm_id: f.credit_rating for f in FIRMS_REGISTRY}
        df = build_credit_table(EXTENDED_STATEMENTS_FY25, ratings_map)
        self.assertEqual(len(df), 5)
        # GNFC is virtually debt-free with huge working capital -> highest Z''-score & Safe zone
        gnfc = df[df["firm_id"] == "GNFC"].iloc[0]
        self.assertGreater(gnfc["z_double_prime"], 8.0)
        self.assertEqual(gnfc["z_zone"], "Safe")


if __name__ == "__main__":
    unittest.main()
