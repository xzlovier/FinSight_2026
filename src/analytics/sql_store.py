"""DuckDB SQL store for querying normalized chemical firm financials and ratios."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import duckdb
import pandas as pd

from src.config import PROCESSED_DATA_DIR


class FinSightDuckDB:
    """Lightweight DuckDB wrapper registering processed CSVs as relational views."""

    def __init__(self, data_dir: str | Path = PROCESSED_DATA_DIR, db_path: Optional[str | Path] = None) -> None:
        self.data_dir = Path(data_dir)
        self.conn = duckdb.connect(str(db_path) if db_path else ":memory:")
        self._register_views()

    def _register_views(self) -> None:
        table_files = {
            "financials": self.data_dir / "financials_fy25.csv",
            "key_ratios": self.data_dir / "key_ratios_fy25.csv",
            "feedstock_chain": self.data_dir / "feedstock_value_chain.csv",
        }
        for view_name, csv_path in table_files.items():
            if csv_path.exists():
                escaped = str(csv_path).replace("'", "''")
                self.conn.execute(
                    f"CREATE OR REPLACE VIEW {view_name} AS SELECT * FROM read_csv_auto('{escaped}', header=true);"
                )

    def query(self, sql: str) -> pd.DataFrame:
        """Execute a read-only SQL query and return a DataFrame."""
        normalized = sql.strip().lower()
        if not (normalized.startswith("select") or normalized.startswith("with")):
            raise ValueError("Only SELECT / WITH read-only queries are permitted.")
        return self.conn.execute(sql).df()

    def top_firms_by_nd_ebitda(self, fy: str = "FY25", limit: int = 3) -> pd.DataFrame:
        """Proof Task B5: Return top firms ranked by ND/EBITDA in a given FY."""
        sql = """
            SELECT
                firm_id,
                firm_name,
                fy,
                scope,
                nd_to_ebitda,
                net_debt_crore,
                credit_rating
            FROM key_ratios
            WHERE fy = ?
            ORDER BY nd_to_ebitda DESC
            LIMIT ?
        """
        return self.conn.execute(sql, [fy, limit]).df()

    def close(self) -> None:
        self.conn.close()
