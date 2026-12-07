"""Brief 07's reading fixes: upright first, amount crops kept clear of the other amount, two readings
of the bank numbers, and the accept decision. No GPU, weights or rendered sets.
"""

import json
import unittest

from training import crops, evaluate07, reading
from training.rules import routing_valid

GOOD = {"routing_number": "011000015", "account_number": "12345678", "check_number": "1001",
        "amount_numeric": "12.50", "amount_written": "twelve and 50/100", "date": "12/01/2026",
        "payee": "Ann Lee", "signature_present": True}


def bank(routing="011000015", account="12345678", check="1001", crop=None):
    whole = json.dumps({"routing_number": routing, "account_number": account, "check_number": check})
    return reading.bank_readings(whole, json.dumps(crop) if crop is not None else whole)


class UprightTests(unittest.TestCase):
    def test_the_micr_line_above_the_amounts_means_upside_down(self):
        up = {"micr_line": [100, 800, 700, 840], "amount_numeric": [750, 400, 880, 440], "amount_written": [100, 480, 700, 530]}
        down = {"micr_line": [300, 160, 900, 200], "amount_numeric": [120, 560, 250, 600], "amount_written": [300, 470, 900, 520]}
        self.assertEqual(reading.upside_down(up), (False, "micr"))
        self.assertEqual(reading.upside_down(down), (True, "micr"))

    def test_one_amount_is_enough_beside_the_micr_line(self):
        self.assertEqual(reading.upside_down({"micr_line": [300, 160, 900, 200], "amount_numeric": [120, 560, 250, 600],
                                              "amount_written": None}), (True, "micr"))

    def test_plain_paper_uses_the_two_amounts(self):
        up = {"micr_line": None, "amount_numeric": [750, 400, 880, 440], "amount_written": [100, 480, 700, 530]}
        down = {"micr_line": None, "amount_numeric": [120, 560, 250, 600], "amount_written": [300, 470, 900, 520]}
        self.assertEqual(reading.upside_down(up), (False, "amounts"))
        self.assertEqual(reading.upside_down(down), (True, "amounts"))

    def test_without_a_rule_the_photo_is_read_as_it_is(self):
        self.assertEqual(reading.upside_down({"micr_line": None, "amount_numeric": [1, 2, 3, 4], "amount_written": None}),
                         (False, None))
        self.assertEqual(reading.upside_down({k: None for k in crops.LOCATE_KEYS}), (False, None))

    def test_a_turned_box(self):
        self.assertEqual(crops.turned((10, 20, 110, 60), (1000, 500)), (890, 440, 990, 480))


class ClearCropTests(unittest.TestCase):
    SIZE = (1600, 1200)

    def test_no_other_amount_keeps_the_reading_margin(self):
        box = (900, 440, 1100, 500)
        rect, f = crops.clear_reading_rect(box, None, self.SIZE)
        self.assertEqual(f, 1.0)
        self.assertEqual(rect, crops.reading_rect(box, self.SIZE))

    def test_the_margin_shrinks_until_the_other_amount_is_out(self):
        fig = (900, 440, 1100, 500)              # 60 high: reading margins 33 left and right, 21 above and below
        words = (200, 515, 1000, 570)            # 15 below the figures
        rect, f = crops.clear_reading_rect(fig, words, self.SIZE)
        self.assertIn(f, (0.5, 0.25))
        self.assertLessEqual(rect[3], words[1])
        self.assertTrue(crops.contains(rect, fig))

    def test_when_even_the_bare_box_reaches_it_the_bare_box_is_read(self):
        fig, words = (900, 440, 1100, 500), (200, 490, 1000, 560)
        rect, f = crops.clear_reading_rect(fig, words, self.SIZE)
        self.assertIsNone(f)
        self.assertEqual(rect, fig)

    def test_reading_rects_shrink_amounts_only(self):
        boxes = {"micr_line": [100, 900, 900, 930], "amount_numeric": [560, 366, 688, 416],
                 "amount_written": [125, 425, 625, 475]}
        got = reading.reading_rects(boxes, self.SIZE)
        self.assertEqual(got["micr_line"][1], 1.0)
        self.assertLess(got["amount_numeric"][1], 1.0)
        self.assertLess(got["amount_written"][1], 1.0)
        self.assertIsNone(reading.reading_rects({**boxes, "amount_written": None}, self.SIZE)["amount_written"])
        self.assertEqual(reading.reading_rects({**boxes, "amount_written": None}, self.SIZE)["amount_numeric"][1], 1.0)


class BankReadingTests(unittest.TestCase):
    def test_agreement(self):
        b = bank()
        self.assertTrue(all(v["agree"] for v in b.values()))
        b = bank(crop={"routing_number": "011000015", "account_number": "12345679", "check_number": "1001"})
        self.assertTrue(b["routing_number"]["agree"])
        self.assertFalse(b["account_number"]["agree"])
        self.assertEqual(b["account_number"], {"whole": "12345678", "crop": "12345679", "agree": False})

    def test_missing_or_invalid_readings_never_agree(self):
        b = reading.bank_readings(json.dumps({"routing_number": None}), json.dumps({"routing_number": None}))
        self.assertFalse(b["routing_number"]["agree"])
        b = reading.bank_readings("not json", None)
        self.assertEqual(b["account_number"], {"whole": None, "crop": None, "agree": False})


class AcceptTests(unittest.TestCase):
    def test_a_clean_check_passes(self):
        self.assertEqual(reading.accept(dict(GOOD), bank(), False), (True, []))

    def test_each_rule(self):
        cases = {
            "routing check": ({"routing_number": "011000016"}, bank(routing="011000016")),
            "routing_number readings differ": ({}, bank(crop={"routing_number": "011000016", "account_number": "12345678"})),
            "account_number readings differ": ({}, bank(crop={"routing_number": "011000015", "account_number": "1234567"})),
            "amounts disagree": ({"amount_numeric": "12.80"}, bank()),
            "amount does not parse": ({"amount_written": None}, bank()),
            "date": ({"date": "13/45/2026"}, bank()),
            "payee": ({"payee": "  "}, bank()),
            "signature": ({"signature_present": False}, bank()),
        }
        for why, (change, b) in cases.items():
            ok, reasons = reading.accept({**GOOD, **change}, b, False)
            self.assertFalse(ok, why)
            self.assertIn(why, reasons)

    def test_plain_paper_never_passes(self):
        self.assertEqual(reading.accept(dict(GOOD), bank(), True), (False, ["plain paper"]))

    def test_invalid_output_fails(self):
        ok, reasons = reading.accept(None, reading.bank_readings("x", None), False)
        self.assertFalse(ok)
        self.assertIn("amount does not parse", reasons)

    def test_routing_numbers_as_node_reads_them(self):
        for routing, want in {"011000015": True, "011000016": False, "01100001": False, "000000000": False,
                              "990000000": False, "500000007": False, None: False}.items():
            self.assertEqual(routing_valid(routing), want, routing)
        for i in range(9):
            wrong = list("011000015")
            wrong[i] = str((int(wrong[i]) + 1) % 10)
            self.assertFalse(routing_valid("".join(wrong)), i)


class FixedReadingTests(unittest.TestCase):
    def steps(self, turned):
        full = json.dumps({**GOOD, "routing_number": "999999999"})
        refull = json.dumps(GOOD)
        out = {"full": {"output": full, "seconds": 1.0}, "locate": {"seconds": 0.5},
               "D:orient": {"upside_down": turned}}
        if turned:
            out["D:full"] = {"output": refull, "seconds": 1.0}
            out["D:locate"] = {"seconds": 0.5}
        out["D:micr_crop"] = {"output": json.dumps({k: GOOD[k] for k in reading.BANK_FIELDS}), "seconds": 0.2}
        out["D:amount_numeric_crop"] = {"output": json.dumps({"amount_numeric": "12.50"}), "seconds": 0.1}
        out["D:amount_written_crop"] = {"output": None, "seconds": 0.0}
        return out

    def test_a_turned_check_uses_its_second_whole_photo_reading(self):
        fields, kept, b, seconds, _ = evaluate07.fixed_reading(self.steps(True))
        self.assertTrue(b["routing_number"]["agree"])
        self.assertEqual(kept, {"amount_written": "no box"})
        self.assertEqual(fields["amount_written"], GOOD["amount_written"])
        self.assertAlmostEqual(seconds, 1.0 + 0.5 + 1.0 + 0.5 + 0.3)

    def test_an_upright_check_keeps_its_first(self):
        fields, _, b, seconds, _ = evaluate07.fixed_reading(self.steps(False))
        self.assertFalse(b["routing_number"]["agree"])
        self.assertEqual(fields["routing_number"], GOOD["routing_number"])   # the crop reading is served
        self.assertAlmostEqual(seconds, 1.8)


class TraceTests(unittest.TestCase):
    def test_tracing_changes_nothing_and_finds_each_character(self):
        from audit import trace as tr
        from checkgen import check
        from tests.synthetic import TEST_SEED, full_hand

        hand = full_hand()
        plain = check.make_check(TEST_SEED, "training", 2, 1, hand, clean=True)
        t = tr.Trace()
        with tr.tracing(t):
            traced = check.make_check(TEST_SEED, "training", 2, 1, hand, clean=True)
        self.assertEqual(plain.encoded, traced.encoded)
        figures = traced.label["amount_numeric"]
        chars = t.field(figures)
        self.assertEqual("".join(c["ch"] for c in chars), figures.replace(" ", ""))
        x0, y0 = (min(p[i] for p in traced.label["geometry"]["boxes"]["amount_numeric"]) for i in (0, 1))
        x1, y1 = (max(p[i] for p in traced.label["geometry"]["boxes"]["amount_numeric"]) for i in (0, 1))
        for c in chars:
            s = c["segments"]
            self.assertTrue(x0 <= s[..., 0].min() and s[..., 0].max() <= x1 and y0 <= s[..., 1].min()
                            and s[..., 1].max() <= y1, c["ch"])
            self.assertIsNone(c["source"])


if __name__ == "__main__":
    unittest.main()
