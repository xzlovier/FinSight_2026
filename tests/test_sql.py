"""Unit tests for Step 2 DuckDB SQL analytics store (Proof Task B5)."""

import unittest

from src.analytics.sql_store import FinSightDuckDB
from src.config import PROCESSED_DATA_DIR


class TestDuckDBStore(unittest.TestCase):
    def test_top_3_nd_ebitda(self) -> None:
        db = FinSightDuckDB(PROCESSED_DATA_DIR)
        try:
            df = db.top_firms_by_nd_ebitda(fy="FY25", limit=3)
            self.assertEqual(len(df), 3)
            self.assertEqual(df.iloc[0]["firm_id"], "AARTIIND")
            self.assertEqual(df.iloc[1]["firm_id"], "TATACHEM")
        finally:
            db.close()

    def test_blocks_non_select_queries(self) -> None:
        db = FinSightDuckDB(PROCESSED_DATA_DIR)
        try:
            with self.assertRaises(ValueError):
                db.query("DROP VIEW financials;")
        finally:
            db.close()


if __name__ == "__main__":
    unittest.main()
