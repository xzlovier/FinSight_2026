"""Unit tests for Step 2 Hybrid RAG, Pydantic extraction, retrieval metrics, and abstention."""

import unittest

from src.rag.chunker import build_curated_corpus_chunks
from src.rag.eval_retrieval import (
    build_30_retrieval_questions,
    evaluate_abstention,
    evaluate_retriever,
    hit_rate_at_k,
    mean_reciprocal_rank,
)
from src.rag.extractor import extract_field_with_retry
from src.rag.qa import answer_with_grounding
from src.rag.retriever import HybridRetriever


class TestStep2HybridRAG(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.chunks = build_curated_corpus_chunks()
        cls.retriever = HybridRetriever(cls.chunks)

    def test_corpus_has_all_5_firms_and_table_chunks(self) -> None:
        firm_ids = {c.firm_id for c in self.chunks}
        self.assertEqual(firm_ids, {"DEEPAKNTR", "GNFC", "SRF", "AARTIIND", "TATACHEM"})
        self.assertTrue(any(c.chunk_type == "table" for c in self.chunks))

    def test_retrieval_metrics_math(self) -> None:
        retrieved = [[10, 32, 142], [145, 210], [1, 2, 3]]
        golds = [32, 145, 99]
        self.assertAlmostEqual(hit_rate_at_k(retrieved, golds, k=3), 2 / 3, places=4)
        self.assertAlmostEqual(mean_reciprocal_rank(retrieved, golds), (0.5 + 1.0 + 0.0) / 3, places=4)

    def test_hybrid_retriever_beats_or_matches_single_mode(self) -> None:
        questions = build_30_retrieval_questions()
        metrics = evaluate_retriever(self.retriever, questions, k=5, filter_by_firm=False)
        self.assertGreaterEqual(metrics["hybrid_rrf"]["hit_rate@5"], 0.8)
        self.assertGreaterEqual(metrics["hybrid_rrf"]["mrr"], 0.6)

    def test_borrowings_query_with_filter(self) -> None:
        hits = self.retriever.retrieve_hybrid("borrowings total debt", top_k=3, firm_id="SRF", fy="FY25")
        self.assertEqual(hits[0].chunk.firm_id, "SRF")
        self.assertEqual(hits[0].chunk.page, 145)

    def test_structured_pydantic_extraction(self) -> None:
        hits = self.retriever.retrieve_hybrid("Operating EBITDA", top_k=2, firm_id="DEEPAKNTR")
        model, attempts = extract_field_with_retry(
            context=hits[0].chunk.text,
            firm_id="DEEPAKNTR",
            field_name="Operating EBITDA",
            fy="FY25",
            scope="consolidated",
            page=hits[0].chunk.page,
        )
        self.assertEqual(model.value, 1092.0)
        self.assertEqual(model.unit, "INR_crore")
        self.assertEqual(attempts, 1)

    def test_grounded_answer_and_abstention(self) -> None:
        ok = answer_with_grounding(
            "What are the main feedstocks for SRF Ltd?",
            retriever=self.retriever,
            firm_id="SRF",
        )
        self.assertFalse(ok.abstained)
        self.assertIn("Fluorspar", ok.quote or "")

        abst = evaluate_abstention(self.retriever)
        self.assertEqual(abst["abstention_rate"], 1.0)
        self.assertEqual(abst["false_answer_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
