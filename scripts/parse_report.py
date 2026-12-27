"""CLI tool for PDF Parser v0: extract page-level text blocks, tables, and OCR flags."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion.pdf_parser import parse_pdf, save_parsed_jsonl, tables_to_dataframes


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse an annual report PDF into JSONL pages + tables.")
    parser.add_argument("pdf_path", type=str, help="Path to PDF file.")
    parser.add_argument("--out", type=str, default=None, help="Output JSONL path.")
    parser.add_argument("--max-pages", type=int, default=None, help="Optional page limit.")
    args = parser.parse_args()

    pdf_file = Path(args.pdf_path)
    out_path = Path(args.out) if args.out else PROJECT_ROOT / "data" / "interim" / f"{pdf_file.stem}.jsonl"

    result = parse_pdf(pdf_file, max_pages=args.max_pages)
    save_parsed_jsonl(result, out_path)
    dfs = tables_to_dataframes(result)

    print(f"Parsed {len(result.pages)}/{result.total_pages} pages from {pdf_file.name}")
    print(f"Extracted {len(dfs)} tables | OCR-flagged pages: {result.ocr_pages}")
    print(f"Parse errors: {len(result.parse_errors)}")
    print(f"Saved JSONL to: {out_path}")


if __name__ == "__main__":
    main()
