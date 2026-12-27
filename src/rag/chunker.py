"""Section-aware and table-aware document chunker with annual report metadata."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel

from src.ingestion.firms import FIRMS_REGISTRY, FY25_CONSOLIDATED_FINANCIALS


class DocumentChunk(BaseModel):
    """A retrievable narrative or table chunk with strict provenance metadata."""

    chunk_id: str
    firm_id: str
    firm_name: str
    fy: str = "FY25"
    scope: Literal["consolidated", "standalone"] = "consolidated"
    section: str
    page: int
    chunk_type: Literal["narrative", "table"]
    text: str


def build_curated_corpus_chunks() -> list[DocumentChunk]:
    """Build section- and table-aware FY25 chunks for all 5 chemical engineering firms.

    Page numbers follow standard Indian Integrated Annual Report / Rating Rationale anatomy
    (MD&A, Financial Statements, Cash Flow, Notes & Credit Rationale) so retrieval evals
    can benchmark gold-page Hit-rate@5 and MRR deterministically even without raw PDFs.
    """
    fin_by_id = {f.firm_id: f for f in FY25_CONSOLIDATED_FINANCIALS}
    chunks: list[DocumentChunk] = []

    for firm in FIRMS_REGISTRY:
        fin = fin_by_id[firm.firm_id]
        fid = firm.firm_id

        # 1. MD&A / Feedstock & Pass-through narrative (Pages 32, 38)
        chunks.append(
            DocumentChunk(
                chunk_id=f"{fid}_FY25_MDA_p32",
                firm_id=fid,
                firm_name=firm.firm_name,
                fy="FY25",
                scope="consolidated",
                section="MD&A",
                page=32,
                chunk_type="narrative",
                text=(
                    f"{firm.firm_name} ({fid}) Main Feedstocks and Import Exposure ({firm.sub_sector}): "
                    f"Primary feedstocks consumed include {', '.join(firm.main_feedstocks)}. "
                    f"Import exposure assessment: {firm.import_exposure_note}."
                ),
            )
        )
        chunks.append(
            DocumentChunk(
                chunk_id=f"{fid}_FY25_MDA_p38",
                firm_id=fid,
                firm_name=firm.firm_name,
                fy="FY25",
                scope="consolidated",
                section="MD&A",
                page=38,
                chunk_type="narrative",
                text=(
                    f"{firm.firm_name} ({fid}) raw material pass-through mechanism ({firm.pass_through_tier} tier): "
                    f"{firm.pass_through_statement}"
                ),
            )
        )

        # 2. Consolidated Statement of Profit & Loss (Page 142) - table-aware intact block
        ebit = fin.ebit_computed
        chunks.append(
            DocumentChunk(
                chunk_id=f"{fid}_FY25_PNL_p142",
                firm_id=fid,
                firm_name=firm.firm_name,
                fy="FY25",
                scope="consolidated",
                section="Consolidated P&L",
                page=142,
                chunk_type="table",
                text=(
                    f"{firm.firm_name} ({fid}) Consolidated Statement of Profit and Loss for FY25 (Unit: INR Crore):\n"
                    f"| Line Item | FY25 (INR Crore) |\n"
                    f"|---|---|\n"
                    f"| Revenue from Operations | {fin.revenue_from_operations:.2f} |\n"
                    f"| Cost of Materials Consumed (Raw Material Cost) | {fin.raw_material_cost:.2f} |\n"
                    f"| Operating EBITDA | {fin.ebitda_reported:.2f} |\n"
                    f"| Depreciation and Amortisation | {fin.depreciation:.2f} |\n"
                    f"| Operating EBIT | {ebit:.2f} |\n"
                    f"| Finance Costs (Interest Expense) | {fin.interest_expense:.2f} |\n"
                    f"| Profit Before Tax (PBT) | {fin.pbt:.2f} |\n"
                    f"| Profit After Tax (PAT) | {fin.pat:.2f} |"
                ),
            )
        )

        # 3. Consolidated Balance Sheet (Page 145) - table-aware intact block
        chunks.append(
            DocumentChunk(
                chunk_id=f"{fid}_FY25_BS_p145",
                firm_id=fid,
                firm_name=firm.firm_name,
                fy="FY25",
                scope="consolidated",
                section="Consolidated Balance Sheet",
                page=145,
                chunk_type="table",
                text=(
                    f"{firm.firm_name} ({fid}) Consolidated Balance Sheet as at March 31, 2025 (FY25, Unit: INR Crore):\n"
                    f"| Balance Sheet Item | FY25 (INR Crore) |\n"
                    f"|---|---|\n"
                    f"| Total Equity / Net Worth | {fin.net_worth:.2f} |\n"
                    f"| Total Borrowings (Total Debt) | {fin.total_debt:.2f} |\n"
                    f"| Cash and Cash Equivalents | {fin.cash_and_equivalents:.2f} |\n"
                    f"| Net Debt | {fin.net_debt:.2f} |\n"
                    f"| Total Current Assets | {fin.current_assets:.2f} |\n"
                    f"| Total Current Liabilities | {fin.current_liabilities:.2f} |"
                ),
            )
        )

        # 4. Consolidated Cash Flow Statement (Page 148)
        chunks.append(
            DocumentChunk(
                chunk_id=f"{fid}_FY25_CF_p148",
                firm_id=fid,
                firm_name=firm.firm_name,
                fy="FY25",
                scope="consolidated",
                section="Consolidated Cash Flow",
                page=148,
                chunk_type="table",
                text=(
                    f"{firm.firm_name} ({fid}) Consolidated Statement of Cash Flows for FY25 (Unit: INR Crore):\n"
                    f"| Cash Flow Item | FY25 (INR Crore) |\n"
                    f"|---|---|\n"
                    f"| Net Cash Flow from Operating Activities (CFO) | {fin.cfo:.2f} |\n"
                    f"| Capital Expenditure / Purchase of PPE (Capex) | {fin.capex:.2f} |"
                ),
            )
        )

        # 5. Credit Rating Rationale & Notes (Page 210)
        chunks.append(
            DocumentChunk(
                chunk_id=f"{fid}_FY25_RATING_p210",
                firm_id=fid,
                firm_name=firm.firm_name,
                fy="FY25",
                scope="consolidated",
                section="Credit Rating Rationale",
                page=210,
                chunk_type="narrative",
                text=(
                    f"{firm.firm_name} ({fid}) Credit Rating Disclosure (FY25): "
                    f"Assigned rating {firm.rating_agency} {firm.credit_rating}. "
                    f"Rating rationale covers liquidity, capex cycle, and business risk profile."
                ),
            )
        )

    return chunks


def chunk_parsed_pdf_jsonl(
    jsonl_path: str | Path,
    firm_id: str,
    firm_name: str,
    fy: str = "FY25",
    scope: Literal["consolidated", "standalone"] = "consolidated",
    max_chars: int = 1200,
) -> list[DocumentChunk]:
    """Convert Parser v0 JSONL pages into section/table-aware DocumentChunks."""
    path = Path(jsonl_path)
    chunks: list[DocumentChunk] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            page_rec = json.loads(line)
            page_num = int(page_rec["page_number"])
            text = (page_rec.get("text") or "").strip()
            if text:
                for idx, start in enumerate(range(0, len(text), max_chars)):
                    segment = text[start : start + max_chars].strip()
                    if segment:
                        chunks.append(
                            DocumentChunk(
                                chunk_id=f"{firm_id}_{fy}_PDF_p{page_num}_n{idx}",
                                firm_id=firm_id,
                                firm_name=firm_name,
                                fy=fy,
                                scope=scope,
                                section="Annual Report PDF",
                                page=page_num,
                                chunk_type="narrative",
                                text=segment,
                            )
                        )
            for t_idx, raw_table in enumerate(page_rec.get("tables") or []):
                if not raw_table:
                    continue
                md_lines = [" | ".join(str(c or "").strip() for c in row) for row in raw_table]
                table_text = "\n".join(md_lines).strip()
                if table_text:
                    chunks.append(
                        DocumentChunk(
                            chunk_id=f"{firm_id}_{fy}_PDF_p{page_num}_t{t_idx}",
                            firm_id=firm_id,
                            firm_name=firm_name,
                            fy=fy,
                            scope=scope,
                            section="Annual Report Table",
                            page=page_num,
                            chunk_type="table",
                            text=table_text,
                        )
                    )
    return chunks


def save_chunks_jsonl(chunks: list[DocumentChunk], output_path: str | Path) -> Path:
    """Persist DocumentChunks as JSONL."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(chunk.model_dump_json() + "\n")
    return out


def load_chunks_jsonl(input_path: str | Path) -> list[DocumentChunk]:
    """Load DocumentChunks from JSONL."""
    path = Path(input_path)
    chunks: list[DocumentChunk] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                chunks.append(DocumentChunk.model_validate_json(line))
    return chunks
