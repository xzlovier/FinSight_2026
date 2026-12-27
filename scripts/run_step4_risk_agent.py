"""End-to-end Step 4 runner: Monte Carlo VaR/CVaR, sensitivity grids, copulas, MVHR, and LangGraph agent."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.graph import run_agent_query
from src.config import PROCESSED_DATA_DIR
from src.ingestion.firms import FIRMS_REGISTRY
from src.risk.copula_hedge import (
    compare_gaussian_vs_t_copula,
    compute_min_variance_hedge_ratio,
)
from src.risk.monte_carlo import build_all_firms_mc_summary, check_mc_convergence
from src.risk.sensitivity import compute_sensitivity_grid

console = Console()


def main() -> None:
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. E2 & E3: 10,000-path Monte Carlo VaR and CVaR for all 5 firms
    mc_df = build_all_firms_mc_summary(n_paths=10_000, seed=42)
    mc_path = PROCESSED_DATA_DIR / "monte_carlo_fy25.csv"
    mc_df.to_csv(mc_path, index=False)

    mc_table = Table(title="Step 4 (E2/E3): 10,000-Path Monte Carlo EBITDA VaR & CVaR (95%)")
    mc_table.add_column("Firm", style="cyan")
    mc_table.add_column("Base EBITDA", justify="right")
    mc_table.add_column("95% VaR Loss", justify="right")
    mc_table.add_column("95% CVaR Loss", justify="right")
    mc_table.add_column("VaR % EBITDA", justify="right")
    mc_table.add_column("CVaR >= VaR", justify="center", style="green")

    for _, r in mc_df.iterrows():
        mc_table.add_row(
            str(r["firm_id"]),
            f"{r['base_ebitda_crore']:,.1f}",
            f"{r['var_95_loss_crore']:,.1f}",
            f"{r['cvar_95_loss_crore']:,.1f}",
            f"{r['var_pct_of_ebitda']:.1f}%",
            str(r["cvar_ge_var"]),
        )
    console.print(mc_table)

    # 2. Convergence check for DEEPAKNTR
    conv_df = check_mc_convergence("DEEPAKNTR")
    conv_path = PROCESSED_DATA_DIR / "mc_convergence.csv"
    conv_df.to_csv(conv_path, index=False)
    console.print(f"[green]Saved Monte Carlo convergence check:[/green] {conv_path}")

    # 3. E4: Commodity & FX sensitivity grid for all 5 firms
    sens_frames = [compute_sensitivity_grid(f.firm_id) for f in FIRMS_REGISTRY]
    sens_df = pd.concat(sens_frames, ignore_index=True)
    sens_path = PROCESSED_DATA_DIR / "sensitivity_fy25.csv"
    sens_df.to_csv(sens_path, index=False)
    console.print(f"[green]Saved sensitivity table ({len(sens_df)} rows):[/green] {sens_path}")

    # 4. E5 & E6 (Stretch): Copula tail amplification & MVHR hedge ratio
    copula_res = compare_gaussian_vs_t_copula()
    rng = np.random.default_rng(7)
    futures_ret = rng.normal(0.0, 0.08, size=250)
    spot_ret = 0.88 * futures_ret + rng.normal(0.0, 0.025, size=250)
    hedge_res = compute_min_variance_hedge_ratio(spot_ret, futures_ret)
    console.print(
        f"[cyan]E5 Copula 99% joint loss:[/cyan] Gaussian={copula_res.gaussian_99_joint_loss_crore} Cr vs "
        f"t-copula={copula_res.t_copula_99_joint_loss_crore} Cr (ratio={copula_res.tail_amplification_ratio}x)"
    )
    console.print(
        f"[cyan]E6 MVHR Hedge Ratio:[/cyan] h*={hedge_res.hedge_ratio_h_star}, "
        f"variance reduction={hedge_res.variance_reduction_pct:.1f}%"
    )

    # 5. F2 & F4: Test LangGraph router on 5 distinct questions
    test_questions = [
        "What are the main feedstocks and import exposure for Deepak Nitrite?",
        "Show the top 3 firms by ND/EBITDA in FY25",
        "Simulate 95% VaR and CVaR under feedstock shocks for GNFC",
        "Compute the Altman Z''-score for Aarti Industries",
        "Compare the 5 firms by ROCE %",
    ]
    agent_runs = []
    for q in test_questions:
        out = run_agent_query(q)
        agent_runs.append({"question": q, "route": out["route"], "firm_id": out.get("firm_id"), "answer": out["answer"]})
        console.print(f"  [bold]{out['route'].upper()}[/bold] | {q}\n    -> {out['answer']}")

    report = {
        "monte_carlo_summary": mc_df.to_dict(orient="records"),
        "convergence": conv_df.to_dict(orient="records"),
        "copula_stretch": copula_res.model_dump(),
        "hedge_stretch": hedge_res.model_dump(),
        "agent_router_runs": agent_runs,
    }
    report_path = PROCESSED_DATA_DIR / "step4_risk_agent_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    console.print(f"[green]Saved Step 4 report:[/green] {report_path}")


if __name__ == "__main__":
    main()
