"""LangGraph router agent dispatching between retrieve, SQL, and compute tools (Proof Task F2)."""

from __future__ import annotations

import os
import re
from typing import Any, Literal, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from src.agent.tools import (
    get_metric,
    query_sql_metrics,
    retrieve_evidence,
    simulate_ebitda_risk,
)
from src.agent.tracing import trace_span

RouteType = Literal["retrieve", "sql", "compute"]


class AgentState(TypedDict, total=False):
    question: str
    firm_id: Optional[str]
    route: RouteType
    tool_output: dict[str, Any]
    answer: str


_FIRM_ALIASES = {
    "deepak": "DEEPAKNTR",
    "deepakntr": "DEEPAKNTR",
    "gnfc": "GNFC",
    "narmada": "GNFC",
    "srf": "SRF",
    "aarti": "AARTIIND",
    "aartiind": "AARTIIND",
    "tata": "TATACHEM",
    "tatachem": "TATACHEM",
}


def detect_firm_id(question: str, explicit_firm_id: Optional[str] = None) -> Optional[str]:
    """Detect one of the 5 indexed firms from the question text."""
    if explicit_firm_id:
        return explicit_firm_id.strip().upper()
    q_lower = question.lower()
    for alias, fid in _FIRM_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", q_lower):
            return fid
    return None


def classify_route(question: str, use_llm: bool = False) -> RouteType:
    """Route a user question to 'compute', 'sql', or 'retrieve'."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if use_llm and api_key and not api_key.startswith("your_"):
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        prompt = (
            "Classify this chemical finance query into exactly one label: "
            "'compute' (Monte Carlo, VaR, CVaR, sensitivity shock, Z-score simulation), "
            "'sql' (ranking, top-N firms, comparing ratios/metrics across firms, SQL aggregation), or "
            "'retrieve' (reading feedstocks, pass-through clauses, qualitative disclosures, credit rationale, or unknown entities).\n"
            f"Question: {question}\nReply with one word only."
        )
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.0),
        )
        label = (resp.text or "").strip().lower()
        if label in {"compute", "sql", "retrieve"}:
            return label  # type: ignore[return-value]

    q_lower = question.lower()
    compute_kw = ("var", "cvar", "monte carlo", "shock", "simulate", "sensitivity", "z-score", "z''")
    sql_kw = ("top ", "rank", "highest", "lowest", "compare", "average", "which firm", "sort", "by nd/ebitda", "by roce")
    if any(kw in q_lower for kw in compute_kw):
        return "compute"
    if any(kw in q_lower for kw in sql_kw):
        return "sql"
    return "retrieve"


def _router_node(state: AgentState) -> AgentState:
    q = state["question"]
    fid = detect_firm_id(q, state.get("firm_id"))
    route = classify_route(q)
    return {"firm_id": fid, "route": route}


def _route_edge(state: AgentState) -> RouteType:
    return state["route"]


def _retrieve_node(state: AgentState) -> AgentState:
    res = retrieve_evidence(state["question"], firm_id=state.get("firm_id"))
    return {"tool_output": res}


def _sql_node(state: AgentState) -> AgentState:
    q_lower = state["question"].lower()
    if "roce" in q_lower:
        sql = "SELECT firm_id, firm_name, roce_pct, ebitda_margin_pct FROM key_ratios ORDER BY roce_pct DESC LIMIT 5"
    elif "margin" in q_lower:
        sql = "SELECT firm_id, firm_name, ebitda_margin_pct, raw_material_pct_sales FROM key_ratios ORDER BY ebitda_margin_pct DESC LIMIT 5"
    elif "raw material" in q_lower:
        sql = "SELECT firm_id, firm_name, raw_material_pct_sales, ebitda_margin_pct FROM key_ratios ORDER BY raw_material_pct_sales DESC LIMIT 5"
    else:
        sql = "SELECT firm_id, firm_name, nd_to_ebitda, net_debt_crore, credit_rating FROM key_ratios ORDER BY nd_to_ebitda DESC LIMIT 3"
    res = query_sql_metrics(sql)
    res["sql"] = sql
    return {"tool_output": res}


def _compute_node(state: AgentState) -> AgentState:
    fid = state.get("firm_id") or "DEEPAKNTR"
    q_lower = state["question"].lower()
    if "z-score" in q_lower or "z''" in q_lower:
        res = get_metric(fid, "FY25", "z_double_prime")
    else:
        res = simulate_ebitda_risk(fid, n_paths=10_000, seed=42)
    return {"tool_output": res}


def _synthesize_node(state: AgentState) -> AgentState:
    route = state["route"]
    out = state.get("tool_output", {})
    if route == "retrieve":
        if out.get("abstained"):
            answer = f"[retrieve -> abstained] insufficient evidence ({out.get('reason', '')})"
        else:
            answer = f"[retrieve] {out.get('answer', '')}"
    elif route == "sql":
        rows = out.get("rows", [])
        top_summary = "; ".join(
            ", ".join(f"{k}={v}" for k, v in row.items()) for row in rows[:3]
        )
        answer = f"[sql] Executed `{out.get('sql')}` -> {top_summary}"
    else:
        if "monte_carlo" in out:
            mc = out["monte_carlo"]
            answer = (
                f"[compute] {mc['firm_id']} (N={mc['n_paths']}): Base EBITDA={mc['base_ebitda_crore']} Cr, "
                f"95% VaR loss={mc['var_95_loss_crore']} Cr ({mc['var_pct_of_ebitda']}%), "
                f"95% CVaR loss={mc['cvar_95_loss_crore']} Cr, "
                f"+20% feedstock shock @ 0% PT={out['feedstock_plus20_0pt_delta_crore']} Cr."
            )
        else:
            answer = f"[compute] {out}"
    return {"answer": answer}


def build_agent_graph():
    """Compile and return the FinSight-Chem LangGraph router."""
    builder = StateGraph(AgentState)
    builder.add_node("router", _router_node)
    builder.add_node("retrieve", _retrieve_node)
    builder.add_node("sql", _sql_node)
    builder.add_node("compute", _compute_node)
    builder.add_node("synthesize", _synthesize_node)

    builder.add_edge(START, "router")
    builder.add_conditional_edges(
        "router",
        _route_edge,
        {"retrieve": "retrieve", "sql": "sql", "compute": "compute"},
    )
    builder.add_edge("retrieve", "synthesize")
    builder.add_edge("sql", "synthesize")
    builder.add_edge("compute", "synthesize")
    builder.add_edge("synthesize", END)
    return builder.compile()


def run_agent_query(question: str, firm_id: Optional[str] = None) -> AgentState:
    """Invoke the compiled LangGraph agent with structured tracing."""
    graph = build_agent_graph()
    with trace_span("langgraph_agent_invoke", route="auto", input_text=question) as span:
        result: AgentState = graph.invoke({"question": question, "firm_id": firm_id})
        span["output_text"] = result.get("answer", "")
        span["metadata"] = {"route": result.get("route"), "firm_id": result.get("firm_id")}
    return result
