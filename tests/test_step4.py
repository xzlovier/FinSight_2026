"""Unit tests for Step 4: Monte Carlo VaR/CVaR, sensitivity, copula/hedging, LangGraph router, and MCP."""

import unittest

import numpy as np

from src.agent.graph import run_agent_query
from src.agent.mcp_server import get_metric as mcp_get_metric, mcp as mcp_server, simulate_ebitda_risk as mcp_sim
from src.agent.tools import get_metric
from src.risk.copula_hedge import compare_gaussian_vs_t_copula, compute_min_variance_hedge_ratio
from src.risk.monte_carlo import check_mc_convergence, compute_var_cvar
from src.risk.sensitivity import compute_sensitivity_grid


class TestStep4RiskAndAgent(unittest.TestCase):
    def test_e2_e3_monte_carlo_var_cvar_and_convergence(self) -> None:
        res = compute_var_cvar("DEEPAKNTR", n_paths=10_000, seed=42)
        self.assertTrue(res.cvar_ge_var)
        self.assertGreaterEqual(res.cvar_95_loss_crore, res.var_95_loss_crore)
        self.assertGreater(res.var_95_loss_crore, 0.0)

        conv = check_mc_convergence("DEEPAKNTR")
        self.assertEqual(len(conv), 5)

    def test_e4_sensitivity_grid_zero_at_100pct_passthrough(self) -> None:
        df = compute_sensitivity_grid("SRF")
        # 2 drivers x 4 shocks x 3 pass-through levels = 24 rows
        self.assertEqual(len(df), 24)
        full_pt = df[df["pass_through_pct"] == 100.0]
        self.assertTrue((full_pt["ebitda_delta_crore"] == 0.0).all())

    def test_e5_e6_copula_and_mvhr(self) -> None:
        cop = compare_gaussian_vs_t_copula(n_paths=25_000)
        self.assertGreater(
            cop.joint_extreme_exceedance_prob_t,
            cop.joint_extreme_exceedance_prob_gaussian,
        )
        self.assertGreater(cop.t_copula_99_joint_loss_crore, cop.gaussian_99_joint_loss_crore)

        rng = np.random.default_rng(1)
        fut = rng.normal(0, 0.05, 200)
        spot = 0.9 * fut + rng.normal(0, 0.01, 200)
        hedge = compute_min_variance_hedge_ratio(spot, fut)
        self.assertGreater(hedge.variance_reduction_pct, 80.0)

    def test_f1_f2_f3_tools_langgraph_and_mcp(self) -> None:
        m = get_metric("DEEPAKNTR", "FY25", "ebitda_reported")
        self.assertEqual(m["value"], 1092.0)

        r1 = run_agent_query("What are the main feedstocks for SRF?")
        self.assertEqual(r1["route"], "retrieve")

        r2 = run_agent_query("Top 3 firms by ND/EBITDA in FY25")
        self.assertEqual(r2["route"], "sql")

        r3 = run_agent_query("Simulate VaR and CVaR for GNFC")
        self.assertEqual(r3["route"], "compute")

        # Verify FastMCP registered tools work cleanly
        self.assertEqual(mcp_server.name, "finsight-chem")
        self.assertEqual(mcp_get_metric("GNFC", "FY25", "revenue_from_operations")["value"], 7892.0)
        self.assertTrue(mcp_sim("SRF", n_paths=1000)["monte_carlo"]["cvar_ge_var"])


if __name__ == "__main__":
    unittest.main()
