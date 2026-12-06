"""MICR line: routing check digit, prefixes, character positions and the clear band."""

import unittest

from PIL import Image

from checkgen import micr
from checkgen.seeding import rng
from tests.synthetic import TEST_SEED

DPI = 300


def read(line, first, last):
    """Characters from position `last` down to `first`, i.e. left to right."""
    return "".join(line.chars.get(p, " ") for p in range(last, first - 1, -1))


class RoutingTests(unittest.TestCase):
    def test_check_digit(self):
        self.assertTrue(micr.routing_valid("011000015"))
        self.assertEqual(micr.routing_check_digit("01100001"), 5)
        for i in range(9):
            wrong = list("011000015")
            wrong[i] = str((int(wrong[i]) + 1) % 10)
            self.assertFalse(micr.routing_valid("".join(wrong)), f"error at digit {i}")

    def test_prefixes(self):
        self.assertFalse(micr.routing_valid("500000007"))   # valid sum, unassigned prefix 50
        self.assertFalse(micr.routing_valid("000000000"))
        self.assertFalse(micr.routing_valid("01100001"))

    def test_sampled_numbers_are_valid_and_cover_both_prefix_ranges(self):
        r = rng(TEST_SEED, "routing")
        prefixes = set()
        for _ in range(3000):
            n = micr.sample_routing(r)
            self.assertTrue(micr.routing_valid(n), n)
            d = [int(c) for c in n]
            self.assertEqual((3 * (d[0] + d[3] + d[6]) + 7 * (d[1] + d[4] + d[7]) + d[2] + d[5] + d[8]) % 10, 0)
            prefixes.add(int(n[:2]))
        self.assertEqual(prefixes, set(range(1, 13)) | set(range(21, 33)))


class LayoutTests(unittest.TestCase):
    routing, account = "011000015", "123456789"

    def test_personal(self):
        line = micr.layout(self.routing, self.account, "1042", business=False, gap=1)
        self.assertFalse([p for p in line.chars if p <= 12], "positions 1-12 must be blank")
        self.assertEqual(read(line, 33, 43), "A011000015A")
        on_us = [p for p in line.chars if 13 <= p <= 32]
        self.assertEqual(min(on_us), 13)
        self.assertLessEqual(max(on_us), 32)
        self.assertEqual(read(line, *line.fields["check_number"]), "1042")
        self.assertEqual(read(line, *line.fields["account_number"]), self.account)
        self.assertEqual(read(line, *line.fields["routing_number"]), self.routing)
        self.assertEqual(max(line.chars), 43)

    def test_business_has_auxiliary_on_us_from_45(self):
        line = micr.layout(self.routing, self.account, "004512", business=True)
        self.assertNotIn(44, line.chars)
        self.assertEqual(min(p for p in line.chars if p > 43), 45)
        self.assertEqual(read(line, 45, 52), "C004512C")
        self.assertEqual(read(line, *line.fields["check_number"]), "004512")
        self.assertEqual(read(line, 13, 13 + len(self.account)), self.account + "C")
        self.assertFalse([p for p in line.chars if p <= 12])

    def test_on_us_field_must_fit(self):
        with self.assertRaises(ValueError):
            micr.layout(self.routing, "1" * 17, "1042", business=False)
        with self.assertRaises(ValueError):
            micr.layout("011000016", self.account, "1042", business=False)

    def test_positions_in_inches(self):
        width = round(6 * DPI)
        x0, x1 = micr.position_x(1, width, DPI)
        self.assertAlmostEqual(width - x1, 5 / 16 * DPI)
        self.assertAlmostEqual(x1 - x0, DPI / 8)
        self.assertAlmostEqual(micr.position_x(2, width, DPI)[1], x0)
        self.assertAlmostEqual(width - micr.position_x(43, width, DPI)[0], (5 / 16 + 43 / 8) * DPI)

    def test_drawn_line_sits_in_its_band(self):
        img = Image.new("RGB", (round(6 * DPI), round(2.75 * DPI)), "white")
        line = micr.layout(self.routing, self.account, "1042", business=False)
        boxes = micr.draw(img, line, DPI, lift_in=0.25)
        x0, y0, x1, y1 = boxes["micr_line"]
        h = img.size[1]
        self.assertGreaterEqual(h - y1, 3 / 16 * DPI - 1e-6)
        self.assertLessEqual(h - y0, 7 / 16 * DPI + 1e-6)
        self.assertAlmostEqual(img.size[0] - x1, (5 / 16 + 12 / 8) * DPI)   # rightmost char is position 13
        with self.assertRaises(ValueError):
            micr.draw(img, line, DPI, lift_in=0.1)
        with self.assertRaises(ValueError):
            micr.draw(img, line, DPI, lift_in=0.35)


if __name__ == "__main__":
    unittest.main()
