"""End-to-end Step 1 runner: ingest 5 chemical firms, compute ratios, fetch live market snapshots, and parse PDFs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import INTERIM_DATA_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR
from src.finance.ratios import build_ratios_dataframe
from src.ingestion.firms import (
    FIRMS_REGISTRY,
    FY25_CONSOLIDATED_FINANCIALS,
    build_feedstock_dataframe,
    download_direct_pdfs,
    export_registry_json,
    fetch_yfinance_snapshots,
)
from src.ingestion.pdf_parser import parse_pdf, save_parsed_jsonl, tables_to_dataframes

console = Console()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FinSight-Chem Step 1 ingestion & ratio pipeline.")
    parser.add_argument("--skip-network", action="store_true", help="Skip yfinance and PDF download network calls.")
    parser.add_argument("--max-pdf-pages", type=int, default=15, help="Max pages to parse per downloaded PDF.")
    args = parser.parse_args()

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    INTERIM_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Save 5-firm registry
    reg_path = export_registry_json(PROCESSED_DATA_DIR / "firms_registry.json")
    console.print(f"[green]Saved registry:[/green] {reg_path} ({len(FIRMS_REGISTRY)} firms)")

    # 2. Save normalized FY25 consolidated financials (INR crore)
    fin_df = pd.DataFrame([f.model_dump() for f in FY25_CONSOLIDATED_FINANCIALS])
    fin_path = PROCESSED_DATA_DIR / "financials_fy25.csv"
    fin_df.to_csv(fin_path, index=False)
    console.print(f"[green]Saved normalized financials:[/green] {fin_path}")

    # 3. Compute & save 7 key ratios + EBITDA/Net Debt reconciliation
    ratios_df = build_ratios_dataframe(FY25_CONSOLIDATED_FINANCIALS)
    ratios_path = PROCESSED_DATA_DIR / "key_ratios_fy25.csv"
    ratios_df.to_csv(ratios_path, index=False)
    console.print(f"[green]Saved key ratios:[/green] {ratios_path}")

    # 4. Save feedstock & pass-through value chain table (A4)
    feedstock_df = build_feedstock_dataframe(FIRMS_REGISTRY)
    feedstock_path = PROCESSED_DATA_DIR / "feedstock_value_chain.csv"
    feedstock_df.to_csv(feedstock_path, index=False)
    console.print(f"[green]Saved feedstock table:[/green] {feedstock_path}")

    # Display summary table
    table = Table(title="FinSight-Chem Step 1: 5 Indian Chemical Engineering Firms (FY25 Consolidated)")
    table.add_column("Firm", style="cyan")
    table.add_column("Rev (Cr)", justify="right")
    table.add_column("EBITDA (Cr)", justify="right")
    table.add_column("EBITDA %", justify="right")
    table.add_column("ROCE %", justify="right")
    table.add_column("ND/EBITDA", justify="right")
    table.add_column("ICR (x)", justify="right")
    table.add_column("Rating", style="magenta")

    for fin, (_, r) in zip(FY25_CONSOLIDATED_FINANCIALS, ratios_df.iterrows()):
        table.add_row(
            fin.firm_id,
            f"{fin.revenue_from_operations:,.1f}",
            f"{fin.ebitda_reported:,.1f}",
            f"{r['ebitda_margin_pct']:.1f}%",
            f"{r['roce_pct']:.1f}%",
            f"{r['nd_to_ebitda']:.2f}x",
            f"{r['interest_cover_x']:.1f}x",
            r["credit_rating"],
        )
    console.print(table)

    if args.skip_network:
        console.print("[yellow]Skipping network fetches (--skip-network).[/yellow]")
        return

    # 5. Fetch live yfinance market snapshot
    console.print("[cyan]Fetching live market snapshots via yfinance...[/cyan]")
    snapshots = fetch_yfinance_snapshots(FIRMS_REGISTRY)
    snap_path = PROCESSED_DATA_DIR / "market_snapshot.json"
    snap_path.write_text(json.dumps(snapshots, indent=2), encoding="utf-8")
    ok_count = sum(1 for s in snapshots if s.get("status") == "ok")
    console.print(f"[green]Market snapshots:[/green] {ok_count}/{len(snapshots)} succeeded -> {snap_path}")

    # 6. Download direct annual report PDFs & run Parser v0
    console.print("[cyan]Checking direct PDF annual report links...[/cyan]")
    dl_results = download_direct_pdfs(RAW_DATA_DIR, FIRMS_REGISTRY)
    for item in dl_results:
        console.print(f"  {item['firm_id']}: {item['status']}")
        if item["status"] == "downloaded" and item["local_path"]:
            parsed = parse_pdf(item["local_path"], max_pages=args.max_pdf_pages)
            out_jsonl = INTERIM_DATA_DIR / f"{item['firm_id']}_sample_pages.jsonl"
            save_parsed_jsonl(parsed, out_jsonl)
            extracted_dfs = tables_to_dataframes(parsed)
            console.print(
                f"    Parsed {len(parsed.pages)}/{parsed.total_pages} pages, "
                f"tables={len(extracted_dfs)}, ocr_pages={parsed.ocr_pages}, "
                f"errors={len(parsed.parse_errors)} -> {out_jsonl}"
            )


if __name__ == "__main__":
    main()
