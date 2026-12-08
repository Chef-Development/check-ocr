"""Brief 06's generator changes, which apply to the training set only.

Covers: the wider training years, upside-down photos, the mix of mismatch kinds, the figure
layouts, payees from random syllables, and the i dots and t bars of CVL words. Each test also
holds the evaluation sets to their old draws, since those sets must not change.
"""

import collections
import json
import re
import unittest

import cv2
import numpy as np

from checkgen import amounts, camera, casing, content, dates, sets, strokes
from checkgen import wordlists as wl
from checkgen.index import REPO
from checkgen.seeding import rng
from tests.synthetic import TEST_SEED, full_hand
from training.rules import numeric_cents

EVALUATION_SETS = ("calibration", "probes", "test", "development")


def fixture_path(name):
    return REPO / "node" / "test" / "fixtures" / name


class TrainingYearTests(unittest.TestCase):
    # Brief 08 closes brief 06's gap: training years are 1990 through 2040, 2026 and 2027 included.
    def test_training_years_are_1990_to_2040(self):
        self.assertEqual(dates.YEARS["training"], tuple(range(1990, 2041)))
        self.assertEqual(dates.YEARS["evaluation"], (2026, 2027))

    def test_training_draws_every_year_evenly(self):
        r = rng(TEST_SEED, "years06")
        years = collections.Counter(dates.sample_date(r, "training").year for _ in range(20000))
        self.assertEqual(set(years), set(range(1990, 2041)))
        self.assertGreater(min(years.values()), 20000 / 51 * 0.7)

    def test_the_committed_date_fixture_is_unchanged(self):
        committed = json.loads(fixture_path("dates.json").read_text())
        self.assertEqual(committed, dates.fixture())


class UpsideDownTests(unittest.TestCase):
    def share(self, share, n=4000):
        turned = 0
        for i in range(n):
            _, angle = camera._place(rng(TEST_SEED, "turn", i), 1800, 825, 1600, 1200, share)
            turned += abs(angle) > 90
        return turned / n

    def test_one_training_photo_in_ten(self):
        self.assertEqual(sets.spec("training").upside_down_share, 0.10)
        self.assertAlmostEqual(self.share(0.10), 0.10, delta=0.015)

    def test_evaluation_sets_keep_the_old_share_and_draws(self):
        for name in EVALUATION_SETS:
            self.assertEqual(sets.spec(name).upside_down_share, camera.CAMERA["upside_down_share"])
        for i in range(200):
            a = camera._place(rng(TEST_SEED, "same", i), 1800, 825, 1600, 1200)
            b = camera._place(rng(TEST_SEED, "same", i), 1800, 825, 1600, 1200, camera.CAMERA["upside_down_share"])
            self.assertTrue(np.array_equal(a[0], b[0]))
            self.assertEqual(a[1], b[1])


class MismatchMixTests(unittest.TestCase):
    def test_a_fifth_mismatched_half_of_them_one_digit(self):
        spec = sets.spec("training")
        self.assertEqual(spec.mismatch, 0.20)
        r = rng(TEST_SEED, "mix")
        n = 30000
        kinds = collections.Counter(amounts.sample_amount(r, spec.mismatch, None, spec.mismatch_weights).mismatch
                                    for _ in range(n))
        mismatched = n - kinds[None]
        self.assertAlmostEqual(mismatched / n, 0.20, delta=0.01)
        self.assertAlmostEqual(kinds["digit_changed"] / mismatched, 0.5, delta=0.02)
        for kind in ("digits_swapped", "factor_of_ten", "cents_differ"):
            self.assertAlmostEqual(kinds[kind] / mismatched, 1 / 6, delta=0.02)

    def test_a_weighted_mismatch_still_does_what_it_says(self):
        r = rng(TEST_SEED, "mix-kind")
        for _ in range(2000):
            a = amounts.sample_amount(r, 1.0, None, amounts.TRAINING_MISMATCH_WEIGHTS)
            self.assertNotEqual(a.cents, a.figure_cents)
            if a.mismatch == "digit_changed":
                d, f = amounts._digits(a.cents), amounts._digits(a.figure_cents)
                self.assertEqual(len(d), len(f))
                self.assertEqual(sum(x != y for x, y in zip(d, f)), 1)

    def test_without_weights_the_draws_are_the_old_shuffle(self):
        for name in EVALUATION_SETS:
            self.assertIsNone(sets.spec(name).mismatch_weights)
        for i in range(300):
            a = amounts.sample_amount(rng(TEST_SEED, "old", i), 0.5)
            b = amounts.sample_amount(rng(TEST_SEED, "old", i), 0.5, None, None)
            self.assertEqual(a, b)

    def test_the_committed_amount_fixture_is_unchanged(self):
        committed = json.loads(fixture_path("amounts.json").read_text())
        self.assertEqual(committed, amounts.fixture(1000))


def layout_of(text):
    t = text.lower().lstrip("$")
    for name, pattern in (("fraction", r"^[\d,]+ \d\d/100$"), ("no", r" no/100$"), ("xx", r" xx/100$"),
                          ("dash", r"\.-$"), ("point", r"\.\d\d$"), ("bare", r"^[\d,]+$")):
        if re.search(pattern, t):
            return name
    raise AssertionError(text)


class FigureLayoutTests(unittest.TestCase):
    def counts(self, layouts, cents, n=6000):
        r = rng(TEST_SEED, "layouts", cents)
        return collections.Counter(layout_of(amounts.figures_form(cents, r, layouts=layouts)) for _ in range(n))

    def test_training_writes_more_of_the_misread_layouts(self):
        self.assertIs(sets.spec("training").figure_layouts, amounts.TRAINING_FIGURE_LAYOUTS)
        old, new = self.counts(None, 4500), self.counts(amounts.TRAINING_FIGURE_LAYOUTS, 4500)
        for layout in ("fraction", "no", "xx", "dash"):
            self.assertGreater(new[layout], old[layout] * 1.15, layout)
        old, new = self.counts(None, 4567), self.counts(amounts.TRAINING_FIGURE_LAYOUTS, 4567)
        self.assertGreater(new["fraction"], old["fraction"] * 2)
        for name, shares in amounts.TRAINING_FIGURE_LAYOUTS.items():
            self.assertEqual(list(shares), list(amounts.FIGURE_LAYOUTS[name]))
            self.assertAlmostEqual(sum(shares.values()), 1.0)

    def test_every_layout_reads_back_to_its_cents(self):
        r = rng(TEST_SEED, "layout-cents")
        for _ in range(3000):
            cents = amounts.sample_cents(r)
            for layouts in (None, amounts.TRAINING_FIGURE_LAYOUTS):
                text = amounts.figures_form(cents, r, dollar_sign=bool(r.random() < 0.3), layouts=layouts)
                for style in casing.STYLES:
                    self.assertEqual(numeric_cents(casing.apply(text, style)), cents, text)

    def test_evaluation_sets_keep_the_old_layouts_and_draws(self):
        for name in EVALUATION_SETS:
            self.assertIsNone(sets.spec(name).figure_layouts)
        for i in range(500):
            a = amounts.figures_form(1200 + i * 37, rng(TEST_SEED, "fig", i))
            b = amounts.figures_form(1200 + i * 37, rng(TEST_SEED, "fig", i), layouts=amounts.FIGURE_LAYOUTS)
            self.assertEqual(a, b)


def is_list_name(word):
    words = {w.lower() for name in ("first_names", "last_names", "business_words", "business_kinds", "towns")
             for w in wl.LISTS[name]}
    return word.lower() in words


class CoinedPayeeTests(unittest.TestCase):
    def test_coined_payees_are_letters_and_not_list_words(self):
        r = rng(TEST_SEED, "coin")
        coined = [content.coined_payee(r) for _ in range(2000)]
        self.assertGreater(len(set(coined)), 1900)
        for p in coined:
            self.assertRegex(p, r"^[A-Z][a-z]*( [A-Z][a-z]*){0,2}$")
        listed = sum(is_list_name(w) for p in coined for w in p.split())
        self.assertLess(listed / sum(len(p.split()) for p in coined), 0.01)

    def test_one_training_payee_in_five(self):
        spec = sets.spec("training")
        self.assertEqual(spec.coined_payee_share, 0.2)
        rules = content.Rules(spec.mismatch, coined_payee_share=spec.coined_payee_share)
        hand, coined, total = full_hand(), 0, 0
        for i in range(1500):
            c = content.sample(rng(TEST_SEED, "payee", i), "training", hand, False, False, rules)
            if c.payee is None:
                continue
            total += 1
            coined += not all(is_list_name(w.strip(",.")) or w.lower() in {"dr.", "jr.", "and", "of", "city"}
                              or w.strip(",.").lower() in {s.lower() for s in wl.BUSINESS_SUFFIXES}
                              or len(w.strip(".")) == 1
                              for w in c.payee.replace("and Sons", "").split())
        self.assertAlmostEqual(coined / total, 0.2, delta=0.03)

    def test_evaluation_sets_draw_no_coined_payee(self):
        for name in EVALUATION_SETS:
            self.assertEqual(sets.spec(name).coined_payee_share, 0.0)
        hand = full_hand()
        for i in range(200):
            a = content.sample(rng(TEST_SEED, "same-payee", i), "evaluation", hand, False, False, content.Rules(0.05))
            b = content.sample(rng(TEST_SEED, "same-payee", i), "evaluation", hand, False, False,
                               content.Rules(0.05, coined_payee_share=0.0))
            self.assertEqual(a, b)


def word_with_marks():
    """A synthetic cursive-like word: a body line, an i dot, a t bar, a comma after it and a speck below."""
    img = np.full((120, 400), 255, np.uint8)
    cv2.line(img, (20, 80), (300, 80), 0, 5)            # the body of the word, at the baseline
    for x in range(30, 300, 40):
        cv2.line(img, (x, 80), (x + 15, 55), 0, 5)        # x-height strokes, so the body band is 55 to 80
        cv2.line(img, (x + 15, 55), (x + 30, 80), 0, 5)
    cv2.circle(img, (110, 35), 4, 0, -1)                 # the i dot, well above the body
    cv2.line(img, (200, 40), (214, 40), 0, 4)            # a t bar, separate from its stem
    cv2.circle(img, (330, 78), 3, 0, -1)                 # punctuation after the word, on the line
    cv2.circle(img, (150, 110), 3, 0, -1)                # a speck below the line
    return img


class WordMarkTests(unittest.TestCase):
    """The memo word "points": clean() drops the dot of the i, so training words keep it now."""

    def test_clean_alone_drops_the_dot_and_the_bar(self):
        s = strokes.from_image(word_with_marks(), word=True)
        self.assertLess(s.height, 40)                       # only the body: rows 52 to 83

    def test_marks_keep_the_dot_and_the_bar_only(self):
        img = word_with_marks()
        raw = strokes.binarize(img)
        kept = strokes.with_marks(raw, strokes.clean(raw))
        self.assertTrue(kept[35, 110], "the i dot")
        self.assertTrue(kept[40, 207], "the t bar")
        self.assertFalse(kept[78, 330], "punctuation after the word")
        self.assertFalse(kept[110, 150], "a speck below the line")
        s = strokes.from_image(img, word=True, marks=True)
        self.assertGreater(s.height, 50)                    # the dot at row 31 is part of the word now

    def test_marks_change_nothing_for_single_characters(self):
        img = word_with_marks()
        a, b = strokes.from_image(img, word=False), strokes.from_image(img, word=False, marks=True)
        self.assertTrue(np.array_equal(a.segments, b.segments))

    def test_every_set_keeps_the_marks(self):
        # Brief 08: cursive words keep their marks in every set, not only in training.
        for name in ("training",) + tuple(EVALUATION_SETS):
            self.assertTrue(sets.spec(name).word_marks, name)


if __name__ == "__main__":
    unittest.main()
