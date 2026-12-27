"""End-to-end Step 3 runner: schema normalization, reconciliation, error taxonomy, E0 stats, and Z''-score."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PROCESSED_DATA_DIR
from src.eval.error_taxonomy import evaluate_error_taxonomy
from src.finance.statements_fy25 import (
    EXTENDED_STATEMENTS_FY25,
    GOLD_ERROR_TAXONOMY_20,
    RAW_20_FIELDS_SAMPLE,
)
from src.finance.validation import NormalizedFieldRecord, validate_and_reconcile
from src.ingestion.firms import FIRMS_REGISTRY
from src.risk.credit import build_credit_table, simulate_normal_benchmark

console = Console()


def main() -> None:
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. D1: Normalize 20 raw fields to INR crore with scope tags
    normalized = [NormalizedFieldRecord.from_raw(rec).model_dump() for rec in RAW_20_FIELDS_SAMPLE]
    norm_df = pd.DataFrame(normalized)
    norm_path = PROCESSED_DATA_DIR / "normalized_20_fields.csv"
    norm_df.to_csv(norm_path, index=False)
    console.print(f"[green]D1 Normalized {len(norm_df)} fields to INR crore:[/green] {norm_path}")

    # 2. D2: Accounting cross-checks + deliberate wrong-value rejection test
    recon_results = [validate_and_reconcile(stmt).model_dump() for stmt in EXTENDED_STATEMENTS_FY25]
    passed_count = sum(1 for r in recon_results if r["passed"])
    console.print(f"[green]D2 Reconciliation:[/green] {passed_count}/{len(recon_results)} firms passed.")

    corrupted = EXTENDED_STATEMENTS_FY25[0].model_copy(update={"total_assets": 9999.0})
    corrupted_check = validate_and_reconcile(corrupted)
    console.print(
        f"[cyan]D2 Planted Wrong-Value Test:[/cyan] passed={corrupted_check.passed}, "
        f"confidence={corrupted_check.confidence}, reason={corrupted_check.errors[0]}"
    )

    # 3. D3: Gold set error taxonomy + Cohen's kappa
    err_df, err_summary = evaluate_error_taxonomy(GOLD_ERROR_TAXONOMY_20)
    err_path = PROCESSED_DATA_DIR / "error_taxonomy_20.csv"
    err_df.to_csv(err_path, index=False)
    console.print(
        f"[green]D3 Error Taxonomy (n=20):[/green] accuracy={err_summary['field_accuracy']:.1%}, "
        f"silent={err_summary['silent_error_rate']:.1%}, loud={err_summary['loud_error_rate']:.1%}, "
        f"Cohen's kappa={err_summary['cohens_kappa']:.3f}"
    )

    # 4. E0: Probability minimum (10,000 normals vs theoretical 5th percentile)
    e0_bench = simulate_normal_benchmark(n_paths=10_000, seed=42)
    console.print(
        f"[green]E0 Normal Sim (N={e0_bench.n_paths}):[/green] "
        f"empirical p05={e0_bench.empirical_p05:.4f} vs theory={e0_bench.theoretical_p05:.4f} "
        f"(abs diff={e0_bench.abs_error:.4f})"
    )

    # 5. A5: Altman Z''-score vs Disclosed Ratings
    ratings_map = {f.firm_id: f.credit_rating for f in FIRMS_REGISTRY}
    credit_df = build_credit_table(EXTENDED_STATEMENTS_FY25, ratings_map)
    credit_path = PROCESSED_DATA_DIR / "credit_zscore_fy25.csv"
    credit_df.to_csv(credit_path, index=False)

    credit_table = Table(title="Step 3 (A5): Altman Z''-Score vs Disclosed Credit Ratings (FY25)")
    credit_table.add_column("Firm", style="cyan")
    credit_table.add_column("X1 (WC/TA)", justify="right")
    credit_table.add_column("X2 (RE/TA)", justify="right")
    credit_table.add_column("X3 (EBIT/TA)", justify="right")
    credit_table.add_column("X4 (Eq/TL)", justify="right")
    credit_table.add_column("Z''-Score", justify="right", style="bold")
    credit_table.add_column("Zone")
    credit_table.add_column("Z'' Bucket", style="green")
    credit_table.add_column("Disclosed", style="magenta")

    for _, row in credit_df.iterrows():
        credit_table.add_row(
            str(row["firm_id"]),
            f"{row['x1_wc_ta']:.3f}",
            f"{row['x2_re_ta']:.3f}",
            f"{row['x3_ebit_ta']:.3f}",
            f"{row['x4_eq_tl']:.2f}",
            f"{row['z_double_prime']:.2f}",
            str(row["z_zone"]),
            str(row["z_implied_rating"]),
            str(row["disclosed_rating"]),
        )
    console.print(credit_table)

    report = {
        "d1_normalized_count": len(norm_df),
        "d2_reconciliation": recon_results,
        "d2_planted_wrong_rejection": corrupted_check.model_dump(),
        "d3_error_taxonomy_summary": err_summary,
        "e0_normal_benchmark": e0_bench.model_dump(),
        "a5_credit_zscore": credit_df.to_dict(orient="records"),
    }
    report_path = PROCESSED_DATA_DIR / "step3_validation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    console.print(f"[green]Saved Step 3 report:[/green] {report_path}")


if __name__ == "__main__":
    main()
