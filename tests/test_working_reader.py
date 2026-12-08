"""Brief 10: the numbers Python and Node.js share, and the geometry fixture Node.js is held to. No GPU."""

import json
import unittest

from training import crops, geometry_fixture, reading, rules
from training.sets import REPO


class SharedNumbersTests(unittest.TestCase):
    def test_reading_json_holds_the_numbers_of_brief_07(self):
        self.assertEqual(crops.MARGIN_X, (0.1, 1.0))
        self.assertEqual(crops.MARGIN_Y, (0.1, 0.6))
        self.assertEqual(crops.READING_MARGIN, (0.55, 0.35))
        self.assertEqual(crops.SHRINK_STEPS, (1.0, 0.75, 0.5, 0.25, 0.0))
        self.assertEqual(crops.CROP_PIXELS, 256 * 32 * 32)
        self.assertEqual((crops.MAX_UPSCALE, crops.MIN_SIDE_PX), (4.0, 4))
        self.assertEqual(reading.MAX_NEW_TOKENS, {"full": 220, "locate": 96, "micr_crop": 64,
                                                  "amount_numeric_crop": 48, "amount_written_crop": 96})


class FixtureTests(unittest.TestCase):
    def test_the_node_fixture_is_what_python_computes_now(self):
        self.assertEqual(json.loads(geometry_fixture.OUT.read_text()), json.loads(geometry_fixture.text()),
                         "run python -m training.geometry_fixture")

    def test_the_fixture_exercises_every_branch(self):
        cases = json.loads(geometry_fixture.OUT.read_text())["cases"]
        got = [v for c in cases for v in c["crops"].values() if v is not None]
        self.assertGreater(len(got), 1000)
        self.assertEqual({v["shrink"] for v in got}, {1.0, 0.75, 0.5, 0.25, 0.0, None})
        self.assertTrue(any(v["cut"] is None for v in got))
        self.assertTrue(any(v["scale"] is not None and v["scale"] < 1 for v in got))
        self.assertTrue(any(v["scale"] == crops.MAX_UPSCALE for v in got))
        self.assertEqual({c["rule"] for c in cases}, {"micr", "amounts", None})
        self.assertTrue(any(x % 1 == 0.5 for v in got for x in v["rect"]))


class RejectTests(unittest.TestCase):
    """Decision 9, on the cases node/test/rules.test.js also runs."""

    def test_the_shared_cases(self):
        cases = json.loads((REPO / "node" / "test" / "fixtures" / "reject.json").read_text())
        self.assertGreater(len(cases), 30)
        for c in cases:
            with self.subTest(c["name"]):
                self.assertEqual(rules.reject_reasons(c["fields"], c["account_lengths"]), c["reject"])

    def test_outcomes(self):
        self.assertEqual(rules.outcome([], []), "pass")
        self.assertEqual(rules.outcome([], ["date"]), "review")
        self.assertEqual(rules.outcome(["routing number check digit"], ["routing check"]), "reject")
        self.assertEqual(rules.reject_reasons(None), ["routing number missing", "account number missing"])


if __name__ == "__main__":
    unittest.main()
