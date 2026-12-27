"""End-to-end Step 2 runner: Hybrid RAG, Pydantic extraction, retrieval benchmark, abstention, and DuckDB."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics.sql_store import FinSightDuckDB
from src.config import DATA_DIR, PROCESSED_DATA_DIR
from src.rag.chunker import build_curated_corpus_chunks, save_chunks_jsonl
from src.rag.eval_retrieval import (
    build_30_retrieval_questions,
    evaluate_abstention,
    evaluate_retriever,
    export_eval_datasets,
)
from src.rag.extractor import extract_field_with_retry
from src.rag.qa import answer_with_grounding
from src.rag.retriever import HybridRetriever

console = Console()


def main() -> None:
    eval_dir = DATA_DIR / "eval"
    chunks = build_curated_corpus_chunks()
    chunks_path = save_chunks_jsonl(chunks, PROCESSED_DATA_DIR / "corpus_chunks.jsonl")
    console.print(f"[green]Built corpus chunks:[/green] {len(chunks)} chunks -> {chunks_path}")

    q_path, u_path = export_eval_datasets(eval_dir)
    console.print(f"[green]Exported eval datasets:[/green] {q_path}, {u_path}")

    retriever = HybridRetriever(chunks)

    # 1. Retrieval Benchmark: Dense vs BM25 vs Hybrid RRF on 30 questions (dev + test)
    questions = build_30_retrieval_questions()
    dev_qs = [q for q in questions if q.split == "dev"]
    test_qs = [q for q in questions if q.split == "test"]

    global_metrics = evaluate_retriever(retriever, questions, k=5, filter_by_firm=False)
    filtered_metrics = evaluate_retriever(retriever, questions, k=5, filter_by_firm=True)
    test_metrics = evaluate_retriever(retriever, test_qs, k=5, filter_by_firm=False)

    bench_table = Table(title="Step 2 Retrieval Benchmark (30 Questions, Global Unfiltered Top-5)")
    bench_table.add_column("Retriever", style="cyan")
    bench_table.add_column("Hit-rate@5 (All 30)", justify="right")
    bench_table.add_column("MRR (All 30)", justify="right")
    bench_table.add_column("Hit-rate@5 (Test 15)", justify="right")
    bench_table.add_column("Firm-Filtered Hit@5", justify="right")

    for method in ["dense", "bm25", "hybrid_rrf"]:
        g = global_metrics[method]
        t = test_metrics[method]
        f = filtered_metrics[method]
        bench_table.add_row(
            method,
            f"{g['hit_rate@5']:.3f}",
            f"{g['mrr']:.3f}",
            f"{t['hit_rate@5']:.3f}",
            f"{f['hit_rate@5']:.3f}",
        )
    console.print(bench_table)

    # 2. Unanswerable Abstention Eval (10 questions)
    abstention_report = evaluate_abstention(retriever)
    console.print(
        f"[green]Unanswerable Eval (n=10):[/green] "
        f"Abstention rate = {abstention_report['abstention_rate']:.1%}, "
        f"False-answer rate = {abstention_report['false_answer_rate']:.1%}"
    )

    # 3. Proof Task C2: Extract 5 structured Pydantic fields from retrieved chunks
    extraction_targets = [
        ("DEEPAKNTR", "Revenue from Operations"),
        ("DEEPAKNTR", "Operating EBITDA"),
        ("SRF", "Total Borrowings"),
        ("GNFC", "Total Equity / Net Worth"),
        ("TATACHEM", "Capital Expenditure"),
    ]
    extracted_items = []
    for fid, field_name in extraction_targets:
        hits = retriever.retrieve_hybrid(field_name, top_k=2, firm_id=fid)
        top_chunk = hits[0].chunk
        model, attempts = extract_field_with_retry(
            context=top_chunk.text,
            firm_id=fid,
            field_name=field_name,
            fy=top_chunk.fy,
            scope=top_chunk.scope,
            page=top_chunk.page,
        )
        extracted_items.append({"attempts": attempts, **model.model_dump()})
    console.print(f"[green]Pydantic structured extraction:[/green] {len(extracted_items)}/5 fields validated.")

    # 4. Proof Task C6: Grounded Q&A sample
    sample_qa = answer_with_grounding(
        "What are the main chemical feedstocks and import exposure for Deepak Nitrite Ltd?",
        retriever=retriever,
        firm_id="DEEPAKNTR",
    )
    console.print(f"[cyan]Sample grounded Q&A:[/cyan] {sample_qa.answer}")

    # 5. Proof Task B5: DuckDB Top 3 firms by ND/EBITDA in FY25
    db = FinSightDuckDB(PROCESSED_DATA_DIR)
    top3_df = db.top_firms_by_nd_ebitda(fy="FY25", limit=3)
    db.close()

    sql_table = Table(title="DuckDB Query (B5): Top 3 Firms by ND/EBITDA in FY25")
    sql_table.add_column("Firm", style="cyan")
    sql_table.add_column("ND/EBITDA", justify="right")
    sql_table.add_column("Net Debt (Cr)", justify="right")
    sql_table.add_column("Rating", style="magenta")
    for _, row in top3_df.iterrows():
        sql_table.add_row(
            str(row["firm_id"]),
            f"{row['nd_to_ebitda']:.2f}x",
            f"{row['net_debt_crore']:,.1f}",
            str(row["credit_rating"]),
        )
    console.print(sql_table)

    # Persist benchmark report
    report = {
        "corpus_chunks": len(chunks),
        "dev_count": len(dev_qs),
        "test_count": len(test_qs),
        "global_retrieval_metrics": global_metrics,
        "test_retrieval_metrics": test_metrics,
        "firm_filtered_retrieval_metrics": filtered_metrics,
        "abstention_eval": {
            "total": abstention_report["total"],
            "abstained": abstention_report["abstained"],
            "abstention_rate": abstention_report["abstention_rate"],
            "false_answer_rate": abstention_report["false_answer_rate"],
        },
        "structured_extractions": extracted_items,
        "top3_nd_ebitda_fy25": top3_df.to_dict(orient="records"),
    }
    report_path = PROCESSED_DATA_DIR / "step2_retrieval_benchmark.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    console.print(f"[green]Saved Step 2 report:[/green] {report_path}")


if __name__ == "__main__":
    main()
