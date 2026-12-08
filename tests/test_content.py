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

    def test_unseen_phrasing_has_no_and_before_the_cents(self):
        for i in range(500):
            r = rng(TEST_SEED, "unseen", i)
            cents = amounts.sample_cents(r)
            text = amounts.unseen_words_form(cents, r)
            self.assertRegex(text, r"^[a-z -]+ (\d\d|xx|no)/100( dollars)?$")
            self.assertNotIn(" and ", f" {text} ".split("/")[0][-6:])
            self.assertFalse(text.split("/")[0].rsplit(" ", 2)[-2] == "and", text)
            if cents % 100:
                self.assertIn(f"{cents % 100:02d}/100", text)
        for i in range(500):   # the training phrasings always put "and" before a fraction
            text = amounts.words_form(int(rng(TEST_SEED, "c", i).integers(100, 10 ** 6)), rng(TEST_SEED, "w", i))
            if "/100" in text:
                self.assertRegex(text, r" and \S+/100")

    def test_forced_kind(self):
        for kind in amounts.MISMATCH_KINDS:
            for i in range(200):
                a = amounts.sample_amount(rng(TEST_SEED, "forced", kind, i), kind=kind)
                self.assertEqual(a.mismatch, kind)
                self.assertNotEqual(a.figure_cents, a.cents)

    def test_number_words(self):
        self.assertEqual(amounts.number_words(1250, hundreds_style=True), "twelve hundred fifty")
        self.assertEqual(amounts.number_words(1250), "one thousand two hundred fifty")
        self.assertEqual(amounts.number_words(2034, hyphen=False), "two thousand thirty four")
        self.assertEqual(amounts.number_words(105, and_after_hundred=True), "one hundred and five")
        self.assertEqual(amounts.number_words(21000, hundreds_style=True), "twenty-one thousand")
        self.assertEqual(amounts.number_words(0), "zero")


class DateTests(unittest.TestCase):
    def test_training_draws_every_year_evaluation_only_its_own(self):
        # Brief 08: training covers 1990 through 2040 with no gap; evaluation stays 2026 and 2027.
        r = rng(TEST_SEED, "dates")
        years = {dates.sample_date(r, "training").year for _ in range(5000)}
        self.assertEqual(years, set(dates.YEARS["training"]))
        self.assertEqual({dates.sample_date(r, "evaluation").year for _ in range(500)}, {2026, 2027})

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
        unseen = {"dth month yyyy": "2nd September 2023", "mm.dd.yyyy": "09.02.2023"}
        self.assertEqual(set(unseen), set(dates.EVALUATION_ONLY_FORMATS))
        for fmt, text in unseen.items():
            self.assertEqual(dates.format_date(d, fmt), text)

    def test_evaluation_only_formats_never_reach_training(self):
        self.assertTrue(set(dates.FORMATS).isdisjoint(dates.EVALUATION_ONLY_FORMATS))
        r = rng(TEST_SEED, "formats")
        self.assertTrue({dates.sample_format(r) for _ in range(3000)}.isdisjoint(dates.EVALUATION_ONLY_FORMATS))
        self.assertEqual({dates.sample_format(r, unseen=True) for _ in range(200)},
                         set(dates.EVALUATION_ONLY_FORMATS))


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
        self.assertEqual(casing.apply("2nd september 2026", "capitalized"), "2nd September 2026")
        for good in ("FIFTY", "fifty", "Fifty", "LLC", "xx/100", "5th", "Twenty-one", "$1,250.00"):
            self.assertTrue(casing.word_case_ok(good), good)
        for bad in ("FIFTy", "HartFord", "TowINg", "5Th", "fIFTY"):
            self.assertFalse(casing.word_case_ok(bad), bad)
        self.assertEqual(casing.apply("Maple Plumbing LLC", "capitalized"), "Maple Plumbing LLC")
        self.assertEqual(casing.apply("Maple Plumbing LLC", "lower"), "maple plumbing llc")

    def test_single_style_whenever_one_covers(self):
        hand = SyntheticHand(ALL_CHARS - set("EGT"))   # small letters always cover amount words
        r = rng(TEST_SEED, "cases")
        for i in range(300):
            text, style = content.amount_words(r, hand.letters, int(r.integers(100, 900000)))
            self.assertLessEqual(casing.letters(text), hand.letters)
            self.assertEqual(text, casing.apply(text, style))

    def test_words_never_mix_cases(self):
        have = ALL_CHARS - {"N", "e"}     # "one", "nine", "seven" need N or e in every style
        r = rng(TEST_SEED, "borrow")
        borrowing = 0
        for i in range(300):
            text, style = content.amount_words(r, have, int(r.integers(100, 900000)))
            self.assertEqual(text, casing.apply(text, style))
            self.assertTrue(all(casing.word_case_ok(w) for w in text.split(" ")), text)
            missing = casing.letters(text) - have
            if missing:
                borrowing += 1
                plain = text.lower()
                self.assertEqual(casing.covered_styles(plain, have), [], text)
                self.assertEqual(len(missing), min(casing.missing(plain, s, have) for s in casing.STYLES))
        self.assertGreater(borrowing, 0)
        self.assertLess(borrowing, 300)

    def test_payees_are_redrawn_before_borrowing(self):
        have = ALL_CHARS - {"A", "e"}          # capitals need A, small letters need e, often
        r = rng(TEST_SEED, "payees")
        for _ in range(300):
            text, style = content.cased(r, have, lambda: content.payee(r, "training"))
            self.assertEqual(text, casing.apply(text, style))
            self.assertLessEqual(casing.letters(text), have)


class RulesTests(unittest.TestCase):
    def test_probe_rules_force_every_kind(self):
        hand = SyntheticHand()
        for i, kind in enumerate(amounts.MISMATCH_KINDS * 25):
            rules = content.Rules(1.0, kind, unseen=False)
            c = content.sample(rng(TEST_SEED, "probe", i), "evaluation", hand, False, False, rules)
            self.assertEqual(c.amount.mismatch, kind)
            self.assertIsNotNone(c.amount_written)

    def test_unseen_formats_only_when_asked(self):
        hand = SyntheticHand()
        seen = set()
        for i in range(400):
            c = content.sample(rng(TEST_SEED, "seen", i), "training", hand, False, False, content.Rules())
            self.assertIsNone(c.unseen_format)
            u = content.sample(rng(TEST_SEED, "unseen", i), "evaluation", hand, False, False,
                               content.Rules(0.05, None, unseen=True))
            if u.date_text is None and u.amount_written is None:
                continue
            self.assertIsNotNone(u.unseen_format)
            seen.add(u.unseen_format)
            if u.unseen_format == amounts.EVALUATION_ONLY_PHRASING:
                self.assertNotRegex(u.amount_written.lower(), r" and \S+/100")
                self.assertIn("/100", u.amount_written)
            else:
                self.assertEqual(u.date_text.lower(), dates.format_date(u.date, u.unseen_format).lower())
        self.assertEqual(seen, set(dates.EVALUATION_ONLY_FORMATS) | {amounts.EVALUATION_ONLY_PHRASING})


if __name__ == "__main__":
    unittest.main()
