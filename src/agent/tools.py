"""JSON-schema tool functions for agent and MCP server (Proof Task F1)."""

from __future__ import annotations

from typing import Any

from src.analytics.sql_store import FinSightDuckDB
from src.config import PROCESSED_DATA_DIR
from src.ingestion.firms import FIRMS_REGISTRY, FY25_CONSOLIDATED_FINANCIALS
from src.rag.chunker import build_curated_corpus_chunks
from src.rag.qa import answer_with_grounding
from src.rag.retriever import HybridRetriever
from src.risk.credit import compute_altman_z_double_prime
from src.finance.statements_fy25 import EXTENDED_STATEMENTS_FY25
from src.risk.monte_carlo import compute_var_cvar
from src.risk.sensitivity import compute_sensitivity_grid

_FIN_MAP = {f.firm_id: f for f in FY25_CONSOLIDATED_FINANCIALS}
_STMT_MAP = {s.firm_id: s for s in EXTENDED_STATEMENTS_FY25}
_RATING_MAP = {f.firm_id: f.credit_rating for f in FIRMS_REGISTRY}
_RETRIEVER: HybridRetriever | None = None


def _get_retriever() -> HybridRetriever:
    global _RETRIEVER
    if _RETRIEVER is None:
        _RETRIEVER = HybridRetriever(build_curated_corpus_chunks())
    return _RETRIEVER


def get_metric(firm: str, fy: str, field: str) -> dict[str, Any]:
    """Look up a normalized financial metric (INR crore) or Altman Z''-score for a firm and FY.

    Parameters
    ----------
    firm:
        Firm ticker ID (e.g. 'DEEPAKNTR', 'GNFC', 'SRF', 'AARTIIND', 'TATACHEM').
    fy:
        Fiscal year label (e.g. 'FY25').
    field:
        Metric name (e.g. 'revenue_from_operations', 'ebitda_reported', 'total_debt', 'net_worth', 'pat', 'z_double_prime').
    """
    fid = firm.strip().upper()
    if fid not in _FIN_MAP:
        return {"error": f"Unknown firm {firm!r}. Valid firms: {sorted(_FIN_MAP)}"}
    fin = _FIN_MAP[fid]
    if fy.strip().upper() != fin.fy:
        return {"error": f"No data for {fid} in {fy!r}; indexed FY is {fin.fy}."}

    data = fin.model_dump()
    data["ebit_computed"] = fin.ebit_computed
    data["net_debt"] = fin.net_debt

    if field == "z_double_prime":
        z_res = compute_altman_z_double_prime(_STMT_MAP[fid], _RATING_MAP[fid])
        return {"firm_id": fid, "fy": fin.fy, "field": field, "value": z_res["z_double_prime"], "unit": "score", "details": z_res}

    if field not in data:
        return {"error": f"Unknown field {field!r}. Available: {sorted(data.keys())}"}

    return {
        "firm_id": fid,
        "firm_name": fin.firm_name,
        "fy": fin.fy,
        "scope": fin.scope,
        "field": field,
        "value": data[field],
        "unit": fin.unit,
    }


def query_sql_metrics(sql: str) -> dict[str, Any]:
    """Run a read-only DuckDB SQL query over `financials`, `key_ratios`, and `feedstock_chain`."""
    db = FinSightDuckDB(PROCESSED_DATA_DIR)
    try:
        df = db.query(sql)
        return {"rows": df.to_dict(orient="records"), "row_count": len(df)}
    finally:
        db.close()


def retrieve_evidence(question: str, firm_id: str | None = None) -> dict[str, Any]:
    """Run grounded Hybrid RRF retrieval + quote-then-answer with abstention."""
    retriever = _get_retriever()
    ans = answer_with_grounding(question=question, retriever=retriever, firm_id=firm_id)
    return ans.model_dump()


def simulate_ebitda_risk(firm_id: str, n_paths: int = 10_000, seed: int = 42) -> dict[str, Any]:
    """Compute Monte Carlo 95% VaR/CVaR and top feedstock sensitivity summary for a firm."""
    fid = firm_id.strip().upper()
    mc = compute_var_cvar(firm_id=fid, n_paths=n_paths, seed=seed)
    sens = compute_sensitivity_grid(firm_id=fid)
    plus20_zero_pt = sens[(sens["driver"] == "Feedstock") & (sens["shock_pct"] == 20.0) & (sens["pass_through_pct"] == 0.0)]
    return {
        "monte_carlo": mc.model_dump(),
        "feedstock_plus20_0pt_delta_crore": float(plus20_zero_pt.iloc[0]["ebitda_delta_crore"]) if len(plus20_zero_pt) else None,
    }
