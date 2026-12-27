"""PDF Parser v0 using PyMuPDF (fitz): page-level text blocks, tables, and OCR detection."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import pymupdf


@dataclass
class ParsedPage:
    """Extracted text, table metadata, and OCR heuristic for a single PDF page."""

    page_number: int
    char_count: int
    block_count: int
    image_count: int
    needs_ocr: bool
    text: str
    tables: list[list[list[Optional[str]]]] = field(default_factory=list)


@dataclass
class ParseReportResult:
    """Structured output and parse error log from parsing an annual report PDF."""

    pdf_path: str
    total_pages: int
    ocr_pages: list[int]
    pages: list[ParsedPage]
    parse_errors: list[str] = field(default_factory=list)


def parse_pdf(
    pdf_path: str | Path,
    max_pages: Optional[int] = None,
    extract_tables: bool = True,
    ocr_char_threshold: int = 40,
) -> ParseReportResult:
    """Extract text blocks with page numbers, tables, and OCR flags from a PDF.

    Parameters
    ----------
    pdf_path:
        Path to the PDF file.
    max_pages:
        Optional limit on the number of pages to parse (useful for quick smoke tests).
    extract_tables:
        Whether to run PyMuPDF table detection on each page.
    ocr_char_threshold:
        Pages with fewer extracted characters than this AND at least 1 embedded image
        are flagged as `needs_ocr=True`.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    doc = pymupdf.open(str(path))
    total_pages = len(doc)
    limit = min(total_pages, max_pages) if max_pages is not None else total_pages

    parsed_pages: list[ParsedPage] = []
    ocr_pages: list[int] = []
    parse_errors: list[str] = []

    try:
        for idx in range(limit):
            page_num = idx + 1
            page = doc[idx]
            try:
                blocks = page.get_text("blocks")
                text_blocks = [b[4].strip() for b in blocks if len(b) >= 5 and isinstance(b[4], str) and b[4].strip()]
                full_text = "\n".join(text_blocks)
                char_count = len(full_text)
                images = page.get_images(full=False)
                needs_ocr = char_count < ocr_char_threshold and len(images) > 0
                if needs_ocr:
                    ocr_pages.append(page_num)

                extracted_tables: list[list[list[Optional[str]]]] = []
                if extract_tables and hasattr(page, "find_tables"):
                    try:
                        table_finder = page.find_tables()
                        for tbl in table_finder.tables:
                            extracted_tables.append(tbl.extract())
                    except Exception as exc:  # pragma: no cover - defensive logging
                        parse_errors.append(f"Page {page_num} table extraction error: {exc}")

                parsed_pages.append(
                    ParsedPage(
                        page_number=page_num,
                        char_count=char_count,
                        block_count=len(text_blocks),
                        image_count=len(images),
                        needs_ocr=needs_ocr,
                        text=full_text,
                        tables=extracted_tables,
                    )
                )
            except Exception as exc:  # pragma: no cover - defensive logging
                parse_errors.append(f"Page {page_num} parse error: {exc}")
    finally:
        doc.close()

    return ParseReportResult(
        pdf_path=str(path),
        total_pages=total_pages,
        ocr_pages=ocr_pages,
        pages=parsed_pages,
        parse_errors=parse_errors,
    )


def tables_to_dataframes(result: ParseReportResult) -> list[tuple[int, pd.DataFrame]]:
    """Convert extracted page tables into (page_number, DataFrame) pairs."""
    dfs: list[tuple[int, pd.DataFrame]] = []
    for page in result.pages:
        for raw_table in page.tables:
            if not raw_table or len(raw_table) < 2:
                continue
            header = [str(col).strip() if col is not None else f"col_{i}" for i, col in enumerate(raw_table[0])]
            rows = raw_table[1:]
            df = pd.DataFrame(rows, columns=header)
            dfs.append((page.page_number, df))
    return dfs


def save_parsed_jsonl(result: ParseReportResult, output_path: str | Path) -> Path:
    """Persist page-level parsed text & metadata as JSONL for downstream Step 2 chunking."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for page in result.pages:
            record: dict[str, Any] = asdict(page)
            record["pdf_path"] = result.pdf_path
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return out
