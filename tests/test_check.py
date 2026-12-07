"""Whole checks drawn with a synthetic hand: labels, determinism, geometry and the MICR band.

The form fonts are needed (python -m checkgen.fonts fetch); without them these tests skip.
"""

import unittest

from checkgen import check, fonts, micr, templates
from tests.synthetic import ALL_CHARS, TEST_SEED, SyntheticHand, full_hand

HAVE_FONTS = all(fonts.font_path(f).exists() for f in fonts.FONTS) and \
    (fonts.FONT_DIR / "gnumicr" / fonts.MICR_FILE).exists()
PRINTED = ["payer_name", "payer_address", "bank_name", "check_number", "routing_number", "account_number"]
HANDWRITTEN = ["amount_numeric", "amount_written", "date", "payee"]


def inside(points, w, h):
    return all(0 <= x <= w and 0 <= y <= h for x, y in points)


def printed(checks):
    """Checks with a printed form (one training check in ten is on plain paper)."""
    return [c for c in checks if c.label["style"]["family"] != "plain_paper"]


@unittest.skipUnless(HAVE_FONTS, "fonts not fetched")
class CheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hand = full_hand()
        cls.flat = [check.make_check(TEST_SEED, "training", u, i, cls.hand, clean=True)
                    for u in range(1, 9) for i in range(3)]
        cls.photos = [check.make_check(TEST_SEED, "training", u, i, cls.hand) for u in range(1, 5) for i in range(3)]

    def test_label_has_every_field(self):
        lab = self.flat[0].label
        for name in check.FIELDS + ["amount_cents", "date_iso", "mismatch", "unseen_format", "geometry", "style",
                     "unit"]:
            self.assertIn(name, lab)
        self.assertEqual(set(lab["geometry"]["boxes"]), set(check.FIELDS) | {"micr_line"})
        self.assertEqual(lab["unit"], {"set": "training", "position": 1, "check": 0})
        self.assertNotIn("writer", str(lab).lower())

    def test_labels_equal_the_drawn_text(self):
        self.assertGreaterEqual(len(printed(self.flat)), 18)
        for c in printed(self.flat + self.photos):
            lab = c.label
            for name in PRINTED + HANDWRITTEN + ["memo"]:
                if lab[name] is None:
                    self.assertNotIn(name, c.drawn)
                    self.assertIsNone(lab["geometry"]["boxes"][name])
                else:
                    self.assertEqual(c.drawn[name], lab[name], name)
                    self.assertIsNotNone(lab["geometry"]["boxes"][name], name)
            self.assertEqual(c.drawn["micr_check_number"], lab["check_number"])
            self.assertTrue(micr.routing_valid(lab["routing_number"]))
            self.assertEqual(lab["signature_present"], lab["geometry"]["boxes"]["signature_present"] is not None)

    def test_true_values(self):
        for c in self.flat:
            lab = c.label
            if lab["mismatch"] is None:
                continue
            self.assertIsNotNone(lab["amount_written"])
            self.assertIn(lab["mismatch"], ("digit_changed", "digits_swapped", "factor_of_ten", "cents_differ"))
        dates = [c.label["date_iso"] for c in self.flat if c.label["date_iso"]]
        self.assertTrue(dates)
        self.assertFalse([d for d in dates if d[:4] in ("2026", "2027")])

    def test_same_inputs_same_bytes(self):
        for clean in (True, False):
            a = check.make_check(TEST_SEED, "training", 3, 1, self.hand, clean=clean)
            b = check.make_check(TEST_SEED, "training", 3, 1, SyntheticHand(
                ALL_CHARS, self.hand.vocabulary, self.hand.strings), clean=clean)
            self.assertEqual(a.encoded, b.encoded)
            self.assertEqual(a.label, b.label)
        same = check.make_check(TEST_SEED, "training", 3, 1, self.hand, clean=True)
        next_check = check.make_check(TEST_SEED, "training", 3, 2, self.hand, clean=True)
        other_seed = check.make_check(TEST_SEED + "x", "training", 3, 1, self.hand, clean=True)
        self.assertNotEqual(same.encoded, next_check.encoded)
        self.assertNotEqual(same.encoded, other_seed.encoded)

    def test_boxes_stay_inside_the_image(self):
        for c in self.flat + self.photos:
            g = c.label["geometry"]
            w, h = g["image_size"]
            self.assertEqual((h, w), c.image.shape[:2])
            self.assertTrue(inside(g["corners"], w, h))
            for name, quad in g["boxes"].items():
                if quad:
                    self.assertTrue(inside(quad, w, h), name)
        for c in self.photos:
            self.assertGreaterEqual(max(c.label["geometry"]["image_size"]), 1280)
            self.assertLessEqual(max(c.label["geometry"]["image_size"]), 1920)

    def test_bottom_band_holds_only_the_micr_line(self):
        micr_fields = {"routing_number", "account_number", "micr_line"}
        for c in printed(self.flat):
            h = c.label["geometry"]["image_size"][1]
            limit = h - micr.CLEAR_BAND_IN * 300
            for name, quad in c.label["geometry"]["boxes"].items():
                if quad and name not in micr_fields:
                    self.assertLessEqual(max(y for _, y in quad), limit + 1e-6, name)
            ys = [y for _, y in c.label["geometry"]["boxes"]["micr_line"]]
            self.assertGreaterEqual(min(ys), h - 7 / 16 * 300 - 1e-6)
            self.assertLessEqual(max(ys), h - 3 / 16 * 300 + 1e-6)

    def test_sizes_and_families(self):
        sizes = {c.label["style"]["check_size"] for c in self.flat}
        self.assertEqual(sizes, {"personal", "business"})
        for c in printed(self.flat):
            fam = c.label["style"]["family"]
            self.assertTrue(fam.startswith("training-"))
            self.assertLess(int(fam.split("-")[1]), templates.FAMILY_COUNTS["training"])
            w, h = c.label["geometry"]["image_size"]
            self.assertEqual((w, h), (1800, 825) if c.label["style"]["check_size"] == "personal" else (2550, 1050))

    def test_plain_paper(self):
        c = check.make_check(TEST_SEED, "training", 1, 0, self.hand, variant="plain_paper", clean=True)
        lab = c.label
        for name in PRINTED:
            self.assertIsNone(lab[name])
        self.assertIsNone(lab["geometry"]["boxes"]["micr_line"])
        self.assertTrue(lab["amount_numeric"].startswith("$"))
        self.assertEqual(lab["style"]["family"], "plain_paper")

    def test_case_policy_in_a_check(self):
        hand = SyntheticHand(ALL_CHARS - set("EGT"), self.hand.vocabulary, self.hand.strings)
        for i in range(3):
            lab = check.make_check(TEST_SEED, "training", 5, i, hand, clean=True).label
            self.assertEqual(lab["style"]["borrowed_letters"], 0)
            for name, style in lab["style"]["case"].items():
                if style:
                    self.assertFalse(set("EGT") & set(lab[name]), name)


if __name__ == "__main__":
    unittest.main()
