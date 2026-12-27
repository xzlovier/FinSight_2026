"""Tests for PDF Parser v0 (Proof Task B2)."""

import tempfile
import unittest
from pathlib import Path

import pymupdf

from src.ingestion.pdf_parser import parse_pdf, save_parsed_jsonl, tables_to_dataframes


class TestPDFParserV0(unittest.TestCase):
    def test_parse_text_table_and_ocr_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = Path(tmpdir) / "sample_report.pdf"
            doc = pymupdf.open()

            # Page 1: text + simple drawn grid table
            p1 = doc.new_page()
            p1.insert_text((50, 50), "Consolidated Statement of Profit and Loss (INR Crore)")
            # Draw a 2x2 table grid
            p1.draw_rect(pymupdf.Rect(50, 80, 250, 110))
            p1.draw_rect(pymupdf.Rect(250, 80, 400, 110))
            p1.draw_rect(pymupdf.Rect(50, 110, 250, 140))
            p1.draw_rect(pymupdf.Rect(250, 110, 400, 140))
            p1.insert_text((60, 100), "Particulars")
            p1.insert_text((260, 100), "FY25")
            p1.insert_text((60, 130), "Revenue")
            p1.insert_text((260, 130), "8,282.00")

            # Page 2: low text + embedded 10x10 PNG image -> triggers needs_ocr=True
            p2 = doc.new_page()
            pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 10, 10), False)
            p2.insert_image(pymupdf.Rect(50, 50, 150, 150), pixmap=pix)

            doc.save(str(pdf_path))
            doc.close()

            result = parse_pdf(pdf_path)
            self.assertEqual(result.total_pages, 2)
            self.assertEqual(result.ocr_pages, [2])
            self.assertIn("Consolidated Statement", result.pages[0].text)

            dfs = tables_to_dataframes(result)
            self.assertGreaterEqual(len(dfs), 1)
            page_num, df = dfs[0]
            self.assertEqual(page_num, 1)
            self.assertGreaterEqual(len(df), 1)

            jsonl_path = Path(tmpdir) / "parsed.jsonl"
            save_parsed_jsonl(result, jsonl_path)
            self.assertTrue(jsonl_path.exists())
            lines = jsonl_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 2)


if __name__ == "__main__":
    unittest.main()
