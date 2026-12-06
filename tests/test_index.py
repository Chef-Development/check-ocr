"""Tests for the parsing helpers in checkgen.index (no real data needed)."""

import collections
import unittest

from checkgen import index as ix


class IndexHelperTests(unittest.TestCase):
    def test_mit_origin_index_is_read_as_a_number(self):
        # .mit files write entry 107 with six digits; by_write uses five.
        self.assertEqual(ix.normalize_origin("f3600_46/d3600_46/d3600_46_000107.png"),
                         "f3600_46/d3600_46/d3600_46_00107.png")
        self.assertEqual(ix.normalize_origin("f0000_14/c0000_14/c0000_14_00007.png"),
                         "f0000_14/c0000_14/c0000_14_00007.png")
        with self.assertRaises(ValueError):
            ix.normalize_origin("f0000_14/d0001_14/d0001_14_00007.png")

    def test_parse_mit_checks_count(self):
        self.assertEqual(ix.parse_mit("2\na.png f/x.png\nb.png f/y.png\n"),
                         [["a.png", "f/x.png"], ["b.png", "f/y.png"]])
        with self.assertRaises(ValueError):
            ix.parse_mit("3\na.png f/x.png\n")

    def test_char_kind(self):
        self.assertEqual([ix.char_kind(c) for c in "7Qq"], ["digit", "upper", "lower"])

    def test_eligibility_rules(self):
        c = collections.Counter({d: 5 for d in ix.DIGITS})
        c.update({x: 1 for x in ix.UPPER + ix.LOWER})
        self.assertTrue(all(ix.nist_is_eligible(c, r) for r in ix.ELIGIBILITY_RULES))
        c["j"] = 0
        self.assertFalse(ix.nist_is_eligible(c, "brief"))
        self.assertTrue(ix.nist_is_eligible(c, "uppercase"))
        self.assertTrue(ix.nist_is_eligible(c, "either-case"))
        c["J"] = 0
        self.assertFalse(ix.nist_is_eligible(c, "either-case"))
        c["J"], c["4"] = 1, 4
        self.assertFalse(ix.nist_is_eligible(c, "uppercase"))


if __name__ == "__main__":
    unittest.main()
