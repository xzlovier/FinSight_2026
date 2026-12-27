"""Model Context Protocol (MCP) server exposing FinSight-Chem tools (Proof Task F3)."""

from __future__ import annotations

from typing import Any

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:  # pragma: no cover - compatibility with mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer

from src.agent.tools import (
    get_metric as _get_metric,
    retrieve_evidence as _retrieve_evidence,
    simulate_ebitda_risk as _simulate_ebitda_risk,
)

mcp = MCPServer("finsight-chem")


@mcp.tool()
def get_metric(firm: str, fy: str, field: str) -> dict[str, Any]:
    """Fetch a normalized financial metric (INR crore) or Z''-score for a chemical firm."""
    return _get_metric(firm=firm, fy=fy, field=field)


@mcp.tool()
def simulate_ebitda_risk(firm_id: str, n_paths: int = 10_000, seed: int = 42) -> dict[str, Any]:
    """Run Monte Carlo EBITDA simulation (95% VaR/CVaR) and feedstock shock sensitivity."""
    return _simulate_ebitda_risk(firm_id=firm_id, n_paths=n_paths, seed=seed)


@mcp.tool()
def retrieve_evidence(question: str, firm_id: str | None = None) -> dict[str, Any]:
    """Retrieve grounded annual report evidence with citations and abstention."""
    return _retrieve_evidence(question=question, firm_id=firm_id)


if __name__ == "__main__":
    mcp.run()
