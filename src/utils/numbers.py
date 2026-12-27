"""Regex-based parsing and unit normalization for Indian financial numbers."""

from __future__ import annotations

import re
from typing import Optional

_NUMBER_RE = re.compile(
    r"""
    ^\s*
    (?P<neg_paren>\()?
    \s*(?:₹|INR|Rs\.?)?\s*
    (?P<sign>[+-])?
    \s*
    (?P<digits>\d{1,3}(?:,\d{2,3})*(?:\.\d+)?|\d+(?:\.\d+)?)
    \s*
    (?P<unit>crores?|cr\.?|lakhs?|lacs?|millions?|mn|billions?|bn)?
    \s*
    (?P<close_paren>\))?
    \s*$
    """,
    re.IGNORECASE | re.VERBOSE,
)

_UNIT_TO_CRORE_FACTOR = {
    "crore": 1.0,
    "crores": 1.0,
    "cr": 1.0,
    "cr.": 1.0,
    "lakh": 0.01,
    "lakhs": 0.01,
    "lac": 0.01,
    "lacs": 0.01,
    "million": 0.1,
    "millions": 0.1,
    "mn": 0.1,
    "billion": 100.0,
    "billions": 100.0,
    "bn": 100.0,
    "rupee": 1e-7,
    "rupees": 1e-7,
    "inr": 1e-7,
}


def parse_indian_number(text: str) -> Optional[float]:
    """Parse an accounting number string such as '(1,234.56)' or '₹12,34,567.89' into a float.

    Returns None for blank placeholders like '-', '--', 'Nil', or 'N/A'.
    Raises ValueError when the string cannot be parsed cleanly.
    """
    if text is None:
        return None
    cleaned = text.strip()
    if cleaned in {"", "-", "--", "—", "Nil", "nil", "NIL", "N/A", "NA", "n/a"}:
        return None

    match = _NUMBER_RE.match(cleaned)
    if not match:
        raise ValueError(f"Could not parse financial number: {text!r}")

    has_open = match.group("neg_paren") is not None
    has_close = match.group("close_paren") is not None
    if has_open != has_close:
        raise ValueError(f"Unbalanced parentheses in financial number: {text!r}")

    value = float(match.group("digits").replace(",", ""))
    if has_open or match.group("sign") == "-":
        value = -abs(value)
    return value


def normalize_to_inr_crore(value: float, unit: str) -> float:
    """Convert a numeric value from a given Indian or international unit to INR crore."""
    key = unit.strip().lower()
    if key not in _UNIT_TO_CRORE_FACTOR:
        raise ValueError(f"Unsupported financial unit: {unit!r}")
    return round(value * _UNIT_TO_CRORE_FACTOR[key], 4)


def parse_to_inr_crore(text: str, default_unit: str = "crore") -> Optional[float]:
    """Parse a number string (possibly containing an inline unit) and normalize to INR crore."""
    if text is None:
        return None
    cleaned = text.strip()
    if cleaned in {"", "-", "--", "—", "Nil", "nil", "NIL", "N/A", "NA", "n/a"}:
        return None

    match = _NUMBER_RE.match(cleaned)
    if not match:
        raise ValueError(f"Could not parse financial number: {text!r}")

    num = parse_indian_number(cleaned)
    if num is None:
        return None
    unit = match.group("unit") or default_unit
    return normalize_to_inr_crore(num, unit)
