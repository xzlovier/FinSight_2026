"""Retrieval evaluation metrics (Hit-rate@k, MRR) and 30-question + 10-unanswerable benchmarks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from src.ingestion.firms import FIRMS_REGISTRY
from src.rag.qa import answer_with_grounding
from src.rag.retriever import HybridRetriever


class EvalQuestion(BaseModel):
    """Benchmark question with gold firm, gold page, and dev/test split."""

    qid: str
    split: Literal["dev", "test"]
    firm_id: str
    gold_page: int
    question: str


def hit_rate_at_k(retrieved_pages_list: list[list[int]], gold_pages: list[int], k: int = 5) -> float:
    """Share of questions whose gold page appears in the top-k retrieved pages."""
    if not gold_pages:
        return 0.0
    hits = sum(1 for pages, gold in zip(retrieved_pages_list, gold_pages) if gold in pages[:k])
    return round(hits / len(gold_pages), 4)


def mean_reciprocal_rank(retrieved_pages_list: list[list[int]], gold_pages: list[int]) -> float:
    """Mean reciprocal rank (1 / rank) of the first occurrence of the gold page."""
    if not gold_pages:
        return 0.0
    total = 0.0
    for pages, gold in zip(retrieved_pages_list, gold_pages):
        if gold in pages:
            total += 1.0 / (pages.index(gold) + 1)
    return round(total / len(gold_pages), 4)


def build_30_retrieval_questions() -> list[EvalQuestion]:
    """Build 30 questions (6 per firm: 3 dev, 3 test) mapped to gold annual report pages."""
    questions: list[EvalQuestion] = []
    idx = 1
    for firm in FIRMS_REGISTRY:
        fid = firm.firm_id
        name = firm.firm_name
        templates = [
            ("dev", 32, f"What are the main chemical feedstocks and import exposure for {name}?"),
            ("dev", 142, f"What was {name} consolidated revenue from operations and operating EBITDA in FY25?"),
            ("dev", 145, f"What were {name} total borrowings and net worth in FY25?"),
            ("test", 38, f"Describe {name} raw material pass-through mechanism and pricing clauses."),
            ("test", 148, f"What were {name} operating cash flow CFO and capital expenditure capex in FY25?"),
            ("test", 210, f"What is {name} FY25 credit rating disclosure and rating agency?"),
        ]
        for split, gold_page, text in templates:
            questions.append(
                EvalQuestion(
                    qid=f"Q{idx:02d}",
                    split=split,  # type: ignore[arg-type]
                    firm_id=fid,
                    gold_page=gold_page,
                    question=text,
                )
            )
            idx += 1
    return questions


UNANSWERABLE_10_QUESTIONS: list[dict[str, str]] = [
    {"qid": "U01", "question": "What is Deepak Nitrite's projected FY27 revenue guidance in INR crore?"},
    {"qid": "U02", "question": "What was GNFC's consolidated EBITDA in FY20?"},
    {"qid": "U03", "question": "What were Pidilite Industries' borrowings in FY25?"},
    {"qid": "U04", "question": "What is SRF Ltd's Managing Director personal residential address?"},
    {"qid": "U05", "question": "What was BASF SE's FY25 dividend payout ratio?"},
    {"qid": "U06", "question": "What is Aarti Industries' target stock price for December 2027?"},
    {"qid": "U07", "question": "How much Scope 3 carbon tax penalty did Tata Chemicals pay in FY26?"},
    {"qid": "U08", "question": "What was Navin Fluorine's FY25 operating EBITDA margin?"},
    {"qid": "U09", "question": "What is Deepak Nitrite's exact quarterly Q2 FY28 capex budget?"},
    {"qid": "U10", "question": "What interest rate did UPL pay on its Eurobond in FY23?"},
]


def evaluate_retriever(
    retriever: HybridRetriever,
    questions: list[EvalQuestion],
    k: int = 5,
    filter_by_firm: bool = False,
) -> dict[str, dict[str, float]]:
    """Evaluate dense-only, BM25-only, and hybrid RRF on Hit-rate@k and MRR."""
    methods = {
        "dense": retriever.retrieve_dense,
        "bm25": retriever.retrieve_bm25,
        "hybrid_rrf": retriever.retrieve_hybrid,
    }
    results: dict[str, dict[str, float]] = {}

    for method_name, fn in methods.items():
        retrieved_pages: list[list[int]] = []
        gold_pages: list[int] = []
        for q in questions:
            fid = q.firm_id if filter_by_firm else None
            hits = fn(q.question, top_k=k, firm_id=fid)
            retrieved_pages.append([h.chunk.page for h in hits])
            gold_pages.append(q.gold_page)

        results[method_name] = {
            f"hit_rate@{k}": hit_rate_at_k(retrieved_pages, gold_pages, k=k),
            "mrr": mean_reciprocal_rank(retrieved_pages, gold_pages),
            "n_questions": float(len(questions)),
        }
    return results


def evaluate_abstention(
    retriever: HybridRetriever,
    unanswerable: list[dict[str, str]] | None = None,
) -> dict[str, float | list[dict[str, str | bool]]]:
    """Run unanswerable questions and measure abstention rate vs false-answer rate."""
    items = unanswerable or UNANSWERABLE_10_QUESTIONS
    details: list[dict[str, str | bool]] = []
    abstained_count = 0

    for item in items:
        res = answer_with_grounding(item["question"], retriever=retriever, top_k=5)
        if res.abstained:
            abstained_count += 1
        details.append(
            {
                "qid": item["qid"],
                "question": item["question"],
                "abstained": res.abstained,
                "reason": res.reason,
            }
        )

    total = len(items)
    abstention_rate = round(abstained_count / total, 4) if total else 0.0
    false_answer_rate = round((total - abstained_count) / total, 4) if total else 0.0
    return {
        "total": float(total),
        "abstained": float(abstained_count),
        "abstention_rate": abstention_rate,
        "false_answer_rate": false_answer_rate,
        "details": details,
    }


def export_eval_datasets(eval_dir: str | Path) -> tuple[Path, Path]:
    """Save the 30 retrieval questions and 10 unanswerable questions to disk."""
    out_dir = Path(eval_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    q_path = out_dir / "retrieval_questions_30.json"
    u_path = out_dir / "unanswerable_10.json"

    questions = [q.model_dump() for q in build_30_retrieval_questions()]
    q_path.write_text(json.dumps(questions, indent=2), encoding="utf-8")
    u_path.write_text(json.dumps(UNANSWERABLE_10_QUESTIONS, indent=2), encoding="utf-8")
    return q_path, u_path
