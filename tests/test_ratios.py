"""Tests for 3-statement reconciliation and 7 key financial ratios (Proof Tasks A2 & A3)."""

import unittest

from src.finance.ratios import build_ratios_dataframe, compute_key_ratios
from src.ingestion.firms import FY25_CONSOLIDATED_FINANCIALS


class TestFinancialRatios(unittest.TestCase):
    def test_five_firms_present_and_consolidated_crore(self) -> None:
        self.assertEqual(len(FY25_CONSOLIDATED_FINANCIALS), 5)
        for firm in FY25_CONSOLIDATED_FINANCIALS:
            self.assertEqual(firm.scope, "consolidated")
            self.assertEqual(firm.unit, "INR_crore")
            self.assertEqual(firm.fy, "FY25")

    def test_gnfc_reconciliation_and_net_cash(self) -> None:
        gnfc = next(f for f in FY25_CONSOLIDATED_FINANCIALS if f.firm_id == "GNFC")
        # GNFC is net-cash: Total Debt (1.0) - Cash (74.2) < 0
        self.assertLess(gnfc.net_debt, 0)
        # Rebuilt EBITDA from PBT + Interest + Depreciation matches total EBITDA (~1116 Cr)
        self.assertAlmostEqual(gnfc.ebitda_rebuilt_from_pbt, 1116.2, delta=1.0)

        ratios = compute_key_ratios(gnfc)
        self.assertLess(ratios["nd_to_ebitda"], 0)
        self.assertGreater(ratios["current_ratio_x"], 4.0)

    def test_ratios_dataframe_columns(self) -> None:
        df = build_ratios_dataframe(FY25_CONSOLIDATED_FINANCIALS)
        expected_cols = {
            "firm_id",
            "ebitda_margin_pct",
            "roce_pct",
            "nd_to_ebitda",
            "interest_cover_x",
            "current_ratio_x",
            "capex_to_ocf_x",
            "raw_material_pct_sales",
            "interpretation",
        }
        self.assertTrue(expected_cols.issubset(set(df.columns)))
        self.assertEqual(len(df), 5)


if __name__ == "__main__":
    unittest.main()
