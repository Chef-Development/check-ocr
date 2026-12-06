"""Amounts, mismatches, dates, name lists and the case policy, without drawing anything."""

import re
import unittest

from checkgen import amounts, casing, content, dates
from checkgen import wordlists as wl
from checkgen.seeding import rng
from tests.synthetic import ALL_CHARS, TEST_SEED, SyntheticHand


def figures_cents(text):
    """Cents of a figures string, for the forms figures_form writes."""
    t = text.lstrip("$").replace(",", "").lower()
    m = re.fullmatch(r"(\d+)(?:\.(\d{2})|\.-| (\d{2}|xx|no)/100)?", t)
    cents = m.group(2) or m.group(3) or "0"
    return int(m.group(1)) * 100 + (int(cents) if cents.isdigit() else 0)


class AmountTests(unittest.TestCase):
    N = 20000

    @classmethod
    def setUpClass(cls):
        cls.samples = [amounts.sample_amount(rng(TEST_SEED, "amount", i)) for i in range(cls.N)]

    def test_band_shares(self):
        total = sum(p for _, p in amounts.BANDS)
        for ((lo, hi), p), name in zip(amounts.BANDS, amounts.BAND_NAMES):
            share = sum(lo < a.cents <= hi for a in self.samples) / self.N
            self.assertAlmostEqual(share, p / total, delta=0.012, msg=name)

    def test_mismatch_share_and_kinds(self):
        mism = [a for a in self.samples if a.mismatch]
        self.assertAlmostEqual(len(mism) / self.N, amounts.MISMATCH_SHARE, delta=0.012)
        kinds = {a.mismatch for a in mism}
        self.assertEqual(kinds, set(amounts.MISMATCH_KINDS))
        for kind in amounts.MISMATCH_KINDS:
            self.assertGreater(sum(a.mismatch == kind for a in mism) / len(mism), 0.15, kind)
        for a in self.samples:
            if a.mismatch:
                self.assertNotEqual(a.figure_cents, a.cents)
                self.assertGreaterEqual(a.figure_cents, 1)
            else:
                self.assertEqual(a.figure_cents, a.cents)

    def test_mismatch_kinds_do_what_they_say(self):
        r = rng(TEST_SEED, "kinds")
        for cents in (100, 1234, 50000, 123456, 99999):
            d = amounts._digits(cents)
            changed = amounts._digits(amounts.mismatch_cents(cents, "digit_changed", r))
            self.assertEqual(sum(a != b for a, b in zip(changed.zfill(len(d)), d)), 1)
            swapped = amounts.mismatch_cents(cents, "digits_swapped", r)
            if swapped is not None:
                self.assertEqual(sorted(amounts._digits(swapped)), sorted(d))
            tenfold = amounts.mismatch_cents(cents, "factor_of_ten", r)
            self.assertIn(tenfold, (cents * 10, cents // 10))
            other = amounts.mismatch_cents(cents, "cents_differ", r)
            self.assertEqual(other // 100, cents // 100)
            self.assertNotEqual(other, cents)

    def test_figures_forms_carry_their_cents(self):
        for i, a in enumerate(self.samples[:3000]):
            r = rng(TEST_SEED, "figures", i)
            self.assertEqual(figures_cents(amounts.figures_form(a.figure_cents, r, dollar_sign=i % 2)),
                             a.figure_cents)

    def test_number_words(self):
        self.assertEqual(amounts.number_words(1250, hundreds_style=True), "twelve hundred fifty")
        self.assertEqual(amounts.number_words(1250), "one thousand two hundred fifty")
        self.assertEqual(amounts.number_words(2034, hyphen=False), "two thousand thirty four")
        self.assertEqual(amounts.number_words(105, and_after_hundred=True), "one hundred and five")
        self.assertEqual(amounts.number_words(21000, hundreds_style=True), "twenty-one thousand")
        self.assertEqual(amounts.number_words(0), "zero")


class DateTests(unittest.TestCase):
    def test_training_never_uses_evaluation_years(self):
        self.assertTrue(set(dates.YEARS["training"]).isdisjoint({2026, 2027}))
        r = rng(TEST_SEED, "dates")
        years = {dates.sample_date(r, "training").year for _ in range(5000)}
        self.assertTrue(years.isdisjoint({2026, 2027}))
        self.assertEqual(years, set(dates.YEARS["training"]))

    def test_every_format_writes_the_date(self):
        import datetime as dt
        d = dt.date(2023, 9, 2)
        expected = {
            "m/d/yyyy": "9/2/2023", "mm/dd/yyyy": "09/02/2023", "m/d/yy": "9/2/23", "mm/dd/yy": "09/02/23",
            "m-d-yyyy": "9-2-2023", "m.d.yy": "9.2.23", "yyyy-mm-dd": "2023-09-02",
            "month d, yyyy": "September 2, 2023", "mon d, yyyy": "Sept 2, 2023",
            "mon. d, yyyy": "Sept. 2, 2023", "month dth, yyyy": "September 2nd, 2023",
            "d month yyyy": "2 September 2023",
        }
        self.assertEqual(set(expected), set(dates.FORMATS))
        for fmt, text in expected.items():
            self.assertEqual(dates.format_date(d, fmt), text)


class NameListTests(unittest.TestCase):
    def test_halves_never_mix(self):
        for name, items in wl.LISTS.items():
            train, ev = set(wl.part(name, "training")), set(wl.part(name, "evaluation"))
            self.assertTrue(train and ev, name)
            self.assertFalse(train & ev, name)
            self.assertEqual(train | ev, set(items), name)

    def test_training_content_uses_only_training_names(self):
        shared = wl.BUSINESS_SUFFIXES + wl.STREET_TYPES + wl.BANK_KINDS
        train_words = {w.lower() for item in shared for w in item.split()}
        eval_words = set()
        for name in wl.LISTS:
            for item in wl.part(name, "training"):
                train_words |= {w.lower() for w in item.split()}
            for item in wl.part(name, "evaluation"):
                eval_words |= {w.lower() for w in item.split()}
        eval_only = eval_words - train_words
        hand = SyntheticHand()
        for i in range(400):
            c = content.sample(rng(TEST_SEED, "content", i), "training", hand, i % 2 == 0, plain=False)
            for text in (c.payee, c.payer_name, " ".join(c.payer_address), c.bank_city, c.memo):
                if text:
                    words = {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z-]*", text)}
                    self.assertFalse(words & eval_only, text)

    def test_bank_names_are_not_real_banks(self):
        self.assertTrue(wl.is_real_bank("Silvergate Bank"))
        self.assertTrue(wl.is_real_bank("Bank of America"))
        self.assertTrue(wl.is_real_bank("The Eaglebank Savings Bank"))
        self.assertFalse(wl.is_real_bank("Amberridge Savings Bank"))
        r = rng(TEST_SEED, "banks")
        for _ in range(500):
            name, _city = content.bank(r, "training")
            self.assertFalse(wl.is_real_bank(name), name)


class CasePolicyTests(unittest.TestCase):
    def test_styles(self):
        self.assertEqual(casing.apply("twenty-one and xx/100", "capitalized"), "Twenty-one And xx/100")
        self.assertEqual(casing.apply("Maple Plumbing LLC", "capitalized"), "Maple Plumbing LLC")
        self.assertEqual(casing.apply("Maple Plumbing LLC", "lower"), "maple plumbing llc")

    def test_single_style_whenever_one_covers(self):
        hand = SyntheticHand(ALL_CHARS - set("EGT"))   # small letters always cover amount words
        r = rng(TEST_SEED, "cases")
        for i in range(300):
            text, style, mixed = content.amount_words(r, hand.letters, int(r.integers(100, 900000)))
            self.assertFalse(mixed)
            self.assertLessEqual(casing.letters(text), hand.letters)
            self.assertEqual(text, casing.apply(text, style))

    def test_mixes_only_when_no_style_covers(self):
        have = ALL_CHARS - {"N", "e"}     # "one", "nine", "seven" need N or e in every style
        r = rng(TEST_SEED, "borrow")
        mixed_count = 0
        for i in range(300):
            text, style, mixed = content.amount_words(r, have, int(r.integers(100, 900000)))
            self.assertLessEqual(casing.letters(text), have)
            if mixed:
                mixed_count += 1
                self.assertEqual(casing.covered_styles(text.lower(), have), [], text)
                self.assertNotEqual(text, casing.apply(text, style))
            else:
                self.assertEqual(text, casing.apply(text, style))
        self.assertGreater(mixed_count, 0)
        self.assertLess(mixed_count, 300)

    def test_payees_are_redrawn_not_mixed(self):
        have = ALL_CHARS - {"A", "e"}          # capitals need A, small letters need e, often
        r = rng(TEST_SEED, "payees")
        for _ in range(300):
            text, style = content.cased(r, have, lambda: content.payee(r, "training"))
            self.assertEqual(text, casing.apply(text, style))
            self.assertLessEqual(casing.letters(text), have)


if __name__ == "__main__":
    unittest.main()
