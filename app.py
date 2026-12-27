"""FinSight-Chem Interactive Dashboard & Grounded Agent App (Proof Task G3)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.graph import run_agent_query
from src.analytics.sql_store import FinSightDuckDB
from src.config import DOCS_DIR, PROCESSED_DATA_DIR
from src.finance.ratios import build_ratios_dataframe
from src.finance.statements_fy25 import EXTENDED_STATEMENTS_FY25
from src.finance.validation import validate_and_reconcile
from src.ingestion.firms import FIRMS_REGISTRY, FY25_CONSOLIDATED_FINANCIALS
from src.risk.credit import build_credit_table
from src.risk.monte_carlo import FIRM_RISK_CALIBRATIONS, compute_var_cvar, simulate_ebitda_paths
from src.risk.sensitivity import compute_sensitivity_grid

st.set_page_config(page_title="FinSight-Chem | Chemical Risk & Financial Intelligence", layout="wide")


@st.cache_data
def load_core_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    fin_df = pd.DataFrame([f.model_dump() for f in FY25_CONSOLIDATED_FINANCIALS])
    ratios_df = build_ratios_dataframe(FY25_CONSOLIDATED_FINANCIALS)
    ratings_map = {f.firm_id: f.credit_rating for f in FIRMS_REGISTRY}
    credit_df = build_credit_table(EXTENDED_STATEMENTS_FY25, ratings_map)
    snap_path = PROCESSED_DATA_DIR / "market_snapshot.json"
    snapshots = json.loads(snap_path.read_text(encoding="utf-8")) if snap_path.exists() else []
    snap_map = {s["firm_id"]: s for s in snapshots}
    return fin_df, ratios_df, credit_df, snap_map


fin_df, ratios_df, credit_df, snap_map = load_core_tables()
firm_profiles = {f.firm_id: f for f in FIRMS_REGISTRY}
stmt_map = {s.firm_id: s for s in EXTENDED_STATEMENTS_FY25}

st.title("FinSight-Chem: Indian Chemical Engineering Financial & Risk Intelligence")
st.caption("FY25 Ind AS Consolidated Scope (INR Crore) | Hybrid RAG + DuckDB + Altman Z'' + Monte Carlo VaR/CVaR + LangGraph")

# Sidebar controls
firm_ids = [f.firm_id for f in FIRMS_REGISTRY]
selected_firm = st.sidebar.selectbox(
    "Select Chemical Firm",
    options=firm_ids,
    format_func=lambda fid: f"{fid} — {firm_profiles[fid].firm_name}",
)
default_pt = int(round(FIRM_RISK_CALIBRATIONS[selected_firm].pass_through * 100))
mc_paths = st.sidebar.slider("Monte Carlo Paths (N)", min_value=1000, max_value=20000, value=10000, step=1000)
pt_override_pct = st.sidebar.slider("Feedstock Pass-Through Override (%)", min_value=0, max_value=100, value=default_pt, step=5)

profile = firm_profiles[selected_firm]
fin_row = fin_df[fin_df["firm_id"] == selected_firm].iloc[0]
rat_row = ratios_df[ratios_df["firm_id"] == selected_firm].iloc[0]
cred_row = credit_df[credit_df["firm_id"] == selected_firm].iloc[0]
recon = validate_and_reconcile(stmt_map[selected_firm])
snap = snap_map.get(selected_firm, {})

# Top KPI row
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("FY25 Revenue", f"₹{fin_row['revenue_from_operations']:,.0f} Cr")
k2.metric("Operating EBITDA", f"₹{fin_row['ebitda_reported']:,.0f} Cr", f"{rat_row['ebitda_margin_pct']:.1f}% margin")
k3.metric("Net Debt / EBITDA", f"{rat_row['nd_to_ebitda']:.2f}x", f"ND ₹{rat_row['net_debt_crore']:,.0f} Cr")
k4.metric("Altman Z''-Score", f"{cred_row['z_double_prime']:.2f}", f"{cred_row['z_zone']} ({cred_row['z_implied_rating']})")
mkt_cap = snap.get("market_cap_crore")
k5.metric("Market Cap (Live)", f"₹{mkt_cap:,.0f} Cr" if mkt_cap else "N/A", f"{profile.rating_agency} {profile.credit_rating}")

tab_overview, tab_risk, tab_sql, tab_chat = st.tabs(
    ["Metrics & Flags", "Monte Carlo & Sensitivity", "Cross-Firm & DuckDB SQL", "Grounded Agent & Eval"]
)

with tab_overview:
    col_left, col_right = st.columns([3, 2])
    with col_left:
        st.subheader("Normalized FY25 Key Ratios (INR Crore, Consolidated)")
        display_ratios = pd.DataFrame(
            {
                "Metric": [
                    "EBITDA Margin (%)",
                    "ROCE (%)",
                    "Net Debt / EBITDA (x)",
                    "Interest Cover (x)",
                    "Current Ratio (x)",
                    "Capex / OCF (x)",
                    "Raw Material % of Sales",
                    "Altman Z''-Score",
                ],
                "Value": [
                    f"{rat_row['ebitda_margin_pct']:.2f}%",
                    f"{rat_row['roce_pct']:.2f}%",
                    f"{rat_row['nd_to_ebitda']:.2f}x",
                    f"{rat_row['interest_cover_x']:.2f}x",
                    f"{rat_row['current_ratio_x']:.2f}x",
                    f"{rat_row['capex_to_ocf_x']:.2f}x",
                    f"{rat_row['raw_material_pct_sales']:.2f}%",
                    f"{cred_row['z_double_prime']:.2f} ({cred_row['z_implied_rating']})",
                ],
            }
        )
        st.dataframe(display_ratios, width="stretch", hide_index=True)
        st.info(rat_row["interpretation"])

    with col_right:
        st.subheader("Reconciliation & Risk Flags")
        if recon.passed:
            st.success(f"Accounting Reconciliation: PASSED (Confidence: {recon.confidence})")
        else:
            st.error(f"Accounting Reconciliation: REJECTED ({'; '.join(recon.errors)})")

        if rat_row["nd_to_ebitda"] > 2.5:
            st.warning(f"Leverage Flag: ND/EBITDA is elevated at {rat_row['nd_to_ebitda']:.2f}x.")
        if rat_row["interest_cover_x"] < 3.0:
            st.warning(f"Coverage Flag: Interest Cover is tight at {rat_row['interest_cover_x']:.2f}x.")
        if rat_row["current_ratio_x"] < 1.0:
            st.warning(f"Liquidity Flag: Current Ratio is below 1.0x ({rat_row['current_ratio_x']:.2f}x).")
        if cred_row["z_double_prime"] < 6.2:
            st.warning(f"Credit Buffer Flag: Z''={cred_row['z_double_prime']:.2f} sits near Grey zone (5.85).")

        st.markdown(f"**Sub-sector:** {profile.sub_sector}")
        st.markdown(f"**Main Feedstocks:** {', '.join(profile.main_feedstocks)}")
        st.markdown(f"**Pass-Through ({profile.pass_through_tier}):** {profile.pass_through_statement}")

with tab_risk:
    pt_frac = pt_override_pct / 100.0
    sim_ebitda, _, base_ebitda = simulate_ebitda_paths(
        selected_firm, n_paths=mc_paths, seed=42, pass_through_override=pt_frac
    )
    mc_res = compute_var_cvar(selected_firm, n_paths=mc_paths, seed=42, pass_through_override=pt_frac)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Base EBITDA", f"₹{mc_res.base_ebitda_crore:,.1f} Cr")
    m2.metric("95% VaR Loss", f"₹{mc_res.var_95_loss_crore:,.1f} Cr", f"{mc_res.var_pct_of_ebitda:.1f}% of EBITDA")
    m3.metric("95% CVaR Loss", f"₹{mc_res.cvar_95_loss_crore:,.1f} Cr")
    m4.metric("P(EBITDA Drop > 20%)", f"{mc_res.prob_ebitda_drop_20pct:.1%}")

    fig = px.histogram(
        x=sim_ebitda,
        nbins=50,
        labels={"x": "Simulated EBITDA (INR Crore)", "y": "Path Count"},
        title=f"{profile.firm_name} — Monte Carlo EBITDA Distribution (N={mc_paths:,}, Pass-Through={pt_override_pct}%)",
    )
    fig.add_vline(x=base_ebitda, line_dash="dash", line_color="green", annotation_text="Base EBITDA")
    fig.add_vline(x=base_ebitda - mc_res.var_95_loss_crore, line_dash="dot", line_color="orange", annotation_text="95% VaR")
    fig.add_vline(x=base_ebitda - mc_res.cvar_95_loss_crore, line_dash="solid", line_color="red", annotation_text="95% CVaR")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Commodity & FX Sensitivity Grid (±10% and ±20% Shocks)")
    sens_df = compute_sensitivity_grid(selected_firm)
    st.dataframe(sens_df, width="stretch", hide_index=True)

with tab_sql:
    st.subheader("5-Firm Peer Comparison")
    merged_peer = ratios_df.merge(
        credit_df[["firm_id", "z_double_prime", "z_zone", "z_implied_rating"]], on="firm_id"
    )
    st.dataframe(
        merged_peer[
            [
                "firm_id",
                "ebitda_margin_pct",
                "roce_pct",
                "nd_to_ebitda",
                "interest_cover_x",
                "current_ratio_x",
                "z_double_prime",
                "credit_rating",
            ]
        ],
        width="stretch",
        hide_index=True,
    )

    st.subheader("DuckDB SQL Explorer")
    default_sql = "SELECT firm_id, nd_to_ebitda, roce_pct, ebitda_margin_pct, credit_rating FROM key_ratios ORDER BY nd_to_ebitda DESC;"
    sql_input = st.text_area("Read-only SQL over `financials`, `key_ratios`, `feedstock_chain`", value=default_sql, height=90)
    if st.button("Run SQL Query"):
        db = FinSightDuckDB(PROCESSED_DATA_DIR)
        try:
            res_df = db.query(sql_input)
            st.dataframe(res_df, width="stretch", hide_index=True)
        except Exception as exc:
            st.error(f"SQL Error: {exc}")
        finally:
            db.close()

with tab_chat:
    st.subheader("LangGraph Grounded Router Chat")
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    user_q = st.text_input(
        "Ask about feedstocks, ratios, SQL rankings, Monte Carlo VaR/CVaR, or Z''-score:",
        placeholder="e.g., Simulate 95% VaR and CVaR under feedstock shocks for GNFC",
    )
    if st.button("Ask FinSight-Chem Agent") and user_q.strip():
        agent_out = run_agent_query(user_q.strip())
        st.session_state["chat_history"].append(
            {
                "question": user_q.strip(),
                "route": agent_out.get("route"),
                "answer": agent_out.get("answer"),
            }
        )

    for entry in reversed(st.session_state["chat_history"]):
        st.markdown(f"**Q:** {entry['question']}  \n**Route:** `{entry['route']}`  \n{entry['answer']}")
        st.divider()

    eval_path = PROCESSED_DATA_DIR / "step5_eval_report.json"
    if eval_path.exists():
        st.subheader("Evaluation Summary (30 RAG Samples + 120 Paired Bootstrap Trials)")
        st.json(json.loads(eval_path.read_text(encoding="utf-8")))

    memo_path = DOCS_DIR / "RISK_MEMOS.md"
    if memo_path.exists():
        with st.expander("View Generated 5-Firm Risk Memos"):
            st.markdown(memo_path.read_text(encoding="utf-8"))
