"""Unit tests for Step 5: RAGAS-style eval, bootstrap 95% CIs, Risk Memos, and Streamlit App."""

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.eval.llm_eval import bootstrap_ci, evaluate_30_rag_samples, run_paired_benchmark_with_ci


class TestStep5EvalAndApp(unittest.TestCase):
    def test_g1_30_sample_rag_eval_and_kappa(self) -> None:
        df, summary = evaluate_30_rag_samples()
        self.assertEqual(len(df), 30)
        self.assertGreaterEqual(summary["mean_faithfulness"], 0.85)
        self.assertGreaterEqual(summary["mean_context_precision"], 0.85)
        self.assertGreater(summary["cohens_kappa_judge_vs_human"], 0.5)

    def test_g2_bootstrap_ci_and_paired_benchmark(self) -> None:
        ci = bootstrap_ci([1.0, 1.0, 0.0, 1.0], n_boot=500, seed=42)
        self.assertLessEqual(ci.ci_low, ci.mean)
        self.assertLessEqual(ci.mean, ci.ci_high)

        bench = run_paired_benchmark_with_ci(n_repeats=3, seed=42)
        self.assertGreater(
            bench["pipeline_accuracy"]["mean"],
            bench["baseline_chat_accuracy"]["mean"],
        )
        self.assertLess(
            bench["pipeline_silent_error_rate"]["mean"],
            bench["baseline_chat_silent_error_rate"]["mean"],
        )

    def test_g3_streamlit_app_renders_cleanly(self) -> None:
        app_path = Path(__file__).resolve().parent.parent / "app.py"
        at = AppTest.from_file(str(app_path), default_timeout=15)
        at.run()
        self.assertFalse(at.exception, f"Streamlit app raised exception: {at.exception}")
        self.assertGreaterEqual(len(at.title), 1)
        self.assertIn("FinSight-Chem", at.title[0].value)


if __name__ == "__main__":
    unittest.main()
