"""Structured output extraction using Pydantic schemas with validation-retry (Proof Task C2)."""

from __future__ import annotations

import os
import re
from typing import Literal, Optional

from pydantic import BaseModel, Field, ValidationError

from src.utils.numbers import parse_to_inr_crore


class ExtractedFinancialField(BaseModel):
    """Pydantic schema for a single extracted financial line item normalized to INR crore."""

    firm_id: str = Field(..., min_length=2)
    field_name: str = Field(..., min_length=2)
    value: float
    unit: Literal["INR_crore"] = "INR_crore"
    fy: str = Field(..., pattern=r"^FY\d{2}$")
    scope: Literal["consolidated", "standalone"] = "consolidated"
    quote: str = Field(..., min_length=5)
    page: Optional[int] = None


class ExtractionBatch(BaseModel):
    """Collection of extracted financial fields from a statement passage."""

    items: list[ExtractedFinancialField]


SYSTEM_PROMPT = (
    "You are a financial extraction engine for Indian Ind AS chemical company filings. "
    "Extract ONLY explicitly stated numbers, convert lakh/million to INR crore, preserve exact "
    "verbatim quotes, and never invent figures."
)

FEW_SHOT_USER_TEMPLATE = """Example Input (DEEPAKNTR, FY25, Consolidated P&L, Page 142):
| Revenue from Operations | 8,282.00 |
| Operating EBITDA | 1,092.00 |

Example JSON:
{{"firm_id": "DEEPAKNTR", "field_name": "Revenue from Operations", "value": 8282.0, "unit": "INR_crore", "fy": "FY25", "scope": "consolidated", "quote": "| Revenue from Operations | 8,282.00 |", "page": 142}}

Now extract field "{field_name}" for {firm_id} ({fy}, {scope}, page {page}) from:
{context}
"""

_TABLE_LINE_RE = re.compile(r"^\|\s*(?P<label>[^|]+?)\s*\|\s*(?P<val>[^|]+?)\s*\|$")


def _deterministic_extract(
    context: str,
    firm_id: str,
    field_name: str,
    fy: str,
    scope: Literal["consolidated", "standalone"],
    page: Optional[int],
    default_unit: str = "crore",
) -> ExtractedFinancialField:
    """Parse structured markdown table or narrative line deterministically into Pydantic model."""
    target = field_name.lower().strip()
    for raw_line in context.splitlines():
        line = raw_line.strip()
        m = _TABLE_LINE_RE.match(line)
        if m:
            label = m.group("label").strip()
            val_str = m.group("val").strip()
            if target in label.lower():
                parsed = parse_to_inr_crore(val_str, default_unit=default_unit)
                if parsed is not None:
                    return ExtractedFinancialField(
                        firm_id=firm_id,
                        field_name=label,
                        value=parsed,
                        unit="INR_crore",
                        fy=fy,
                        scope=scope,
                        quote=line,
                        page=page,
                    )
    raise ValueError(f"Field {field_name!r} not found in provided context for {firm_id} {fy}.")


def extract_field_with_retry(
    context: str,
    firm_id: str,
    field_name: str,
    fy: str = "FY25",
    scope: Literal["consolidated", "standalone"] = "consolidated",
    page: Optional[int] = None,
    default_unit: str = "crore",
    use_llm: bool = False,
    max_retries: int = 2,
) -> tuple[ExtractedFinancialField, int]:
    """Extract a single field into ExtractedFinancialField, retrying on validation errors.

    Returns (validated_model, attempts_used). Uses Gemini structured output when
    `use_llm=True` and `GEMINI_API_KEY` is present; otherwise runs deterministic extraction.
    """
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if use_llm and api_key and not api_key.startswith("your_"):
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        prompt = FEW_SHOT_USER_TEMPLATE.format(
            field_name=field_name,
            firm_id=firm_id,
            fy=fy,
            scope=scope,
            page=page if page is not None else "unknown",
            context=context,
        )
        last_err = ""
        for attempt in range(1, max_retries + 2):
            full_prompt = prompt if not last_err else f"{prompt}\nFix validation error: {last_err}"
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=full_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=ExtractedFinancialField,
                ),
            )
            try:
                model = ExtractedFinancialField.model_validate_json(response.text)
                return model, attempt
            except (ValidationError, ValueError) as exc:
                last_err = str(exc)

    # Deterministic structured fallback (always offline-safe)
    model = _deterministic_extract(
        context=context,
        firm_id=firm_id,
        field_name=field_name,
        fy=fy,
        scope=scope,
        page=page,
        default_unit=default_unit,
    )
    return model, 1
