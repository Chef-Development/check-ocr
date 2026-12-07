"""The Python port of node/rules.js, held to the same fixtures as the Node tests."""

import datetime as dt
import json
import unittest
from pathlib import Path

from training.rules import iso_date, numeric_cents, written_cents

FIXTURES = Path(__file__).resolve().parent.parent / "node" / "test" / "fixtures"
TODAY = dt.date(2026, 12, 31)  # the Node date test's fixed today
KINDS = {"digit_changed", "digits_swapped", "factor_of_ten", "cents_differ"}


class AmountFixtureTests(unittest.TestCase):
    """The same three checks as node/test/amounts.test.js."""

    @classmethod
    def setUpClass(cls):
        cls.samples = json.loads((FIXTURES / "amounts.json").read_text())

    def test_fixture_shape(self):
        self.assertEqual(len(self.samples), 1200)
        self.assertEqual(sum(s["unseen_format"] is None for s in self.samples), 1000)
        for s in self.samples[1000:]:
            self.assertEqual(s["unseen_format"], "fraction without and")
        for s in self.samples:
            self.assertTrue(s["mismatch"] is None or s["mismatch"] in KINDS, s["mismatch"])

    def test_consistent_pairs_parse_to_the_stored_cents(self):
        for s in self.samples:
            if s["mismatch"] is None:
                self.assertEqual(numeric_cents(s["figures"]), s["cents"], s["figures"])
                self.assertEqual(written_cents(s["words"]), s["cents"], s["words"])

    def test_mismatched_pairs_disagree_and_the_words_carry_the_amount(self):
        for s in self.samples:
            if s["mismatch"] is not None:
                figures, words = numeric_cents(s["figures"]), written_cents(s["words"])
                self.assertEqual(words, s["cents"], s["words"])
                self.assertEqual(figures, s["figures_cents"], s["figures"])
                self.assertNotEqual(figures, words, f"{s['figures']} / {s['words']}")


class DateFixtureTests(unittest.TestCase):
    """The same checks as node/test/dates.test.js."""

    @classmethod
    def setUpClass(cls):
        cls.samples = json.loads((FIXTURES / "dates.json").read_text())

    def test_fixture_covers_the_evaluation_only_formats(self):
        unseen = sorted({s["format"] for s in self.samples if s["unseen_format"]})
        self.assertEqual(unseen, ["dth month yyyy", "mm.dd.yyyy"])
        self.assertEqual(len({s["format"] for s in self.samples}), 14)

    def test_every_date_parses_to_the_stored_iso_date(self):
        for s in self.samples:
            self.assertEqual(iso_date(s["text"], TODAY), s["iso"], f"{s['format']}: {s['text']}")


class JavaScriptSemanticsTests(unittest.TestCase):
    """Places where Python's regular expressions differ from JavaScript's."""

    def test_end_anchor_does_not_accept_a_final_newline(self):
        # JavaScript's $ only matches at the very end; Python's also before a final newline.
        self.assertEqual(numeric_cents("12.50"), 1250)
        self.assertEqual(numeric_cents("12.50\n"), 1250)  # trim() removes it first
        self.assertIsNone(iso_date("2026-01-05\nx", TODAY))

    def test_digits_are_ascii_only(self):
        self.assertIsNone(numeric_cents("١٢.٥٠"))  # Arabic-Indic digits: \d in Python, not in JavaScript
        self.assertIsNone(iso_date("٢٠٢٦-01-05", TODAY))

    def test_word_boundary_is_ascii(self):
        # In JavaScript "é" is not a word character, so "\band" matches after it and the amount
        # reads as ten dollars five cents. Python's own \b would find no boundary and return None.
        self.assertEqual(written_cents("ten éand 5 cents"), 1005)
        self.assertEqual(written_cents("ten and 5 cents"), 1005)

    def test_figures(self):
        cases = {
            "$*1,234.56*": 123456, "1234.56": 123456, "45": 4500, ".99": 99, "100 xx/100": 10000,
            "100 XX/100": 10000, "100 no/100": 10000, "100 05/100": 10005, "12.00--": 1200, "12.—": 1200,
            "1,23.00": None, "12.5": None, "": None, "$": None, "twelve": None,
        }
        for text, cents in cases.items():
            self.assertEqual(numeric_cents(text), cents, text)
        self.assertIsNone(numeric_cents(None))

    def test_words(self):
        cases = {
            "One Hundred Forty And 78/100": 14078, "twenty and no/100": 2000, "Two Hundred Six 82/100": 20682,
            "seventy and fifteen cents": 7015, "five dollars only": 500, "1,250 and 00/100": 125000,
            "one thousand one hundred": 110000, "zero and 50/100": 50, "and 50/100": 50,
            "hundred": None, "one one": None, "twenty and 120 cents": None, "ten 5/100 extra": None,
            "one thousand thousand": None, "one hundred and": 10000,
        }
        for text, cents in cases.items():
            self.assertEqual(written_cents(text), cents, text)

    def test_dates(self):
        cases = {
            "2026-1-5": "2026-01-05", "1/5/26": "2026-01-05", "1/5/27": "2027-01-05", "1/5/28": "1928-01-05",
            "Sept. 3, 2025": "2025-09-03", "3rd March 2026": "2026-03-03", "02/30/2026": None,
            "13/01/2026": None, "Smarch 3, 2026": None, "1/5/2028": None, "1/5/1899": None,
        }
        for text, iso in cases.items():
            self.assertEqual(iso_date(text, TODAY), iso, text)


if __name__ == "__main__":
    unittest.main()
