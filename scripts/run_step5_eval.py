"""End-to-end Step 5 evaluation runner: RAGAS-style metrics, bootstrap CIs, Risk Memos, and Final Report."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DOCS_DIR, PROCESSED_DATA_DIR
from src.eval.llm_eval import evaluate_30_rag_samples, run_paired_benchmark_with_ci
from src.finance.ratios import build_ratios_dataframe
from src.finance.statements_fy25 import EXTENDED_STATEMENTS_FY25
from src.ingestion.firms import FIRMS_REGISTRY, FY25_CONSOLIDATED_FINANCIALS
from src.risk.credit import build_credit_table
from src.risk.monte_carlo import build_all_firms_mc_summary

console = Console()


def generate_risk_memos() -> Path:
    """Generate concise, evidence-grounded credit & feedstock risk memos for all 5 firms."""
    ratios_df = build_ratios_dataframe(FY25_CONSOLIDATED_FINANCIALS).set_index("firm_id")
    ratings_map = {f.firm_id: f.credit_rating for f in FIRMS_REGISTRY}
    credit_df = build_credit_table(EXTENDED_STATEMENTS_FY25, ratings_map).set_index("firm_id")
    mc_df = build_all_firms_mc_summary(n_paths=10_000, seed=42).set_index("firm_id")
    fin_map = {f.firm_id: f for f in FY25_CONSOLIDATED_FINANCIALS}

    lines = [
        "# FinSight-Chem: FY25 Chemical Engineering Risk Memos",
        "",
        "*Prepared across 5 NSE/BSE-listed Indian chemical engineering firms (Ind AS Consolidated, INR Crore).*",
        "",
    ]

    for firm in FIRMS_REGISTRY:
        fid = firm.firm_id
        fin = fin_map[fid]
        rat = ratios_df.loc[fid]
        cred = credit_df.loc[fid]
        mc = mc_df.loc[fid]

        flags = []
        if rat["nd_to_ebitda"] > 2.5:
            flags.append(f"Elevated leverage (`ND/EBITDA = {rat['nd_to_ebitda']:.2f}x`)")
        if rat["interest_cover_x"] < 3.0:
            flags.append(f"Tight interest coverage (`ICR = {rat['interest_cover_x']:.2f}x`)")
        if rat["current_ratio_x"] < 1.0:
            flags.append(f"Negative working capital (`Current Ratio = {rat['current_ratio_x']:.2f}x`)")
        if mc["var_pct_of_ebitda"] > 40.0:
            flags.append(f"High feedstock/FX earnings-at-risk (`95% VaR = {mc['var_pct_of_ebitda']:.1f}%` of EBITDA)")
        if cred["z_double_prime"] < 6.2:
            flags.append(f"Altman $Z''$ near Grey threshold (`Z'' = {cred['z_double_prime']:.2f}`, implied `{cred['z_implied_rating']}` vs disclosed `{firm.credit_rating}`)")
        if not flags:
            flags.append("No acute balance-sheet or liquidity breach flags under FY25 baseline.")

        lines.extend(
            [
                f"## {firm.firm_name} (`{fid}` | BSE: `{firm.bse_code}`)",
                f"- **Sub-sector:** {firm.sub_sector} | **Disclosed Rating:** `{firm.rating_agency} {firm.credit_rating}`",
                f"- **FY25 Snapshot (INR Cr):** Revenue `{fin.revenue_from_operations:,.1f}` | Operating EBITDA `{fin.ebitda_reported:,.1f}` (`{rat['ebitda_margin_pct']:.1f}%`) | PAT `{fin.pat:,.1f}` | Net Debt `{fin.net_debt:,.1f}` (`{rat['nd_to_ebitda']:.2f}x` EBITDA) | ROCE `{rat['roce_pct']:.1f}%`",
                f"- **Credit Risk ($Z''$-Score):** `{cred['z_double_prime']:.2f}` (`{cred['z_zone']}` zone, implied `{cred['z_implied_rating']}`)",
                f"- **Feedstock & Pass-Through:** {', '.join(firm.main_feedstocks)} | Tier: **{firm.pass_through_tier}** — {firm.pass_through_statement}",
                f"- **Monte Carlo Risk (N=10,000):** 95% VaR Loss = `{mc['var_95_loss_crore']:,.1f}` Cr (`{mc['var_pct_of_ebitda']:.1f}%` of EBITDA) | 95% CVaR Loss = `{mc['cvar_95_loss_crore']:,.1f}` Cr",
                f"- **Key Risk Flags:** {'; '.join(flags)}",
                "",
            ]
        )

    lines.extend(
        [
            "---",
            "## Portfolio-Level Limits & Caveats",
            "- Cross-sectional sample size is 5 Indian chemical engineering firms (FY25 consolidated scope); results represent sanity-checked scenario benchmarks rather than statistical population proofs.",
            "- Monte Carlo shock volatilities and pass-through rates are calibrated from MD&A/rating rationales and should be re-estimated as multi-year quarterly time series are ingested.",
        ]
    )

    out_path = DOCS_DIR / "RISK_MEMOS.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def main() -> None:
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. G1: RAGAS-style eval + Judge vs Human kappa on 30 samples
    rag_df, rag_summary = evaluate_30_rag_samples()
    rag_eval_path = PROCESSED_DATA_DIR / "step5_rag_eval_30.csv"
    rag_df.to_csv(rag_eval_path, index=False)
    console.print(
        f"[green]G1 RAG Eval (n=30):[/green] Faithfulness={rag_summary['mean_faithfulness']:.3f}, "
        f"Relevance={rag_summary['mean_answer_relevance']:.3f}, "
        f"Context Precision={rag_summary['mean_context_precision']:.3f}, "
        f"Judge-Human Kappa={rag_summary['cohens_kappa_judge_vs_human']:.3f}"
    )

    # 2. G2: 3-repeat paired benchmark with 95% bootstrap CIs
    bench = run_paired_benchmark_with_ci(n_repeats=3, seed=42)
    table = Table(title="Step 5 (G2): Paired Benchmark (3 Repeats x 40 Items = 120 Trials, 95% Bootstrap CI)")
    table.add_column("System", style="cyan")
    table.add_column("Accuracy (95% CI)", justify="right")
    table.add_column("Silent Error Rate (95% CI)", justify="right")

    pa = bench["pipeline_accuracy"]
    ps = bench["pipeline_silent_error_rate"]
    ba = bench["baseline_chat_accuracy"]
    bs = bench["baseline_chat_silent_error_rate"]
    table.add_row(
        "FinSight-Chem Pipeline",
        f"{pa['mean']:.1%} [{pa['ci_low']:.1%}, {pa['ci_high']:.1%}]",
        f"{ps['mean']:.1%} [{ps['ci_low']:.1%}, {ps['ci_high']:.1%}]",
    )
    table.add_row(
        "Baseline Un-grounded Chat",
        f"{ba['mean']:.1%} [{ba['ci_low']:.1%}, {ba['ci_high']:.1%}]",
        f"{bs['mean']:.1%} [{bs['ci_low']:.1%}, {bs['ci_high']:.1%}]",
    )
    console.print(table)

    # 3. Generate Firm Risk Memos
    memo_path = generate_risk_memos()
    console.print(f"[green]Generated Risk Memos:[/green] {memo_path}")

    report_path = PROCESSED_DATA_DIR / "step5_eval_report.json"
    report_path.write_text(
        json.dumps({"g1_rag_eval": rag_summary, "g2_paired_bootstrap": bench}, indent=2),
        encoding="utf-8",
    )
    console.print(f"[green]Saved Step 5 eval report:[/green] {report_path}")


if __name__ == "__main__":
    main()
