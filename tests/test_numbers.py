"""Tests for Indian accounting number parsing and INR crore normalization (Proof Task B3)."""

import unittest

from src.utils.numbers import normalize_to_inr_crore, parse_indian_number, parse_to_inr_crore


class TestIndianNumberParser(unittest.TestCase):
    def test_parentheses_negative(self) -> None:
        self.assertEqual(parse_indian_number("(1,234.56)"), -1234.56)

    def test_indian_commas_and_rupee_symbol(self) -> None:
        self.assertEqual(parse_indian_number("₹12,34,567.89"), 1234567.89)
        self.assertEqual(parse_indian_number("Rs. -450.25"), -450.25)

    def test_nil_and_dashes(self) -> None:
        self.assertIsNone(parse_indian_number("-"))
        self.assertIsNone(parse_indian_number("Nil"))
        self.assertIsNone(parse_indian_number("  "))

    def test_unit_normalization_to_crore(self) -> None:
        self.assertEqual(normalize_to_inr_crore(1500.0, "lakh"), 15.0)
        self.assertEqual(normalize_to_inr_crore(28947.0, "million"), 2894.7)
        self.assertEqual(parse_to_inr_crore("(2,500 lakh)"), -25.0)
        self.assertEqual(parse_to_inr_crore("3,072 mn"), 307.2)

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            parse_indian_number("(123.45")
        with self.assertRaises(ValueError):
            normalize_to_inr_crore(10.0, "grams")


if __name__ == "__main__":
    unittest.main()
