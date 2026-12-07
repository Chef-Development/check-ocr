"""Brief 06's crop reading: boxes, jittered crops, scaling, task choice, the three-step merge and
the repetition stop. No GPU, weights or rendered sets: labels and photos are synthetic.
"""

import collections
import json
import unittest

import numpy as np
from PIL import Image

from training import crops, examples, images, reading
from tests.test_training import GEOMETRY, label, quad

FIELDS = examples.field_order()


def geometry(**boxes):
    g = json.loads(json.dumps(GEOMETRY))
    g["boxes"].update(boxes)
    return g


class BoxTests(unittest.TestCase):
    def test_upright_box_around_a_tilted_quad(self):
        self.assertEqual(crops.upright([[10, 20], [110, 30], [105, 60], [5, 50]]), (5, 20, 110, 60))
        self.assertIsNone(crops.upright(None))

    def test_thousandths_widen_outward_and_clamp(self):
        self.assertEqual(crops.to_thousandths((160.5, 120.2, 800.1, 600), (1600, 1200)), [100, 100, 501, 500])
        self.assertEqual(crops.to_thousandths((-5, -1, 1700, 1300), (1600, 1200)), [0, 0, 1000, 1000])
        box = crops.from_thousandths([100, 100, 501, 500], (1600, 1200))
        self.assertTrue(crops.contains(box, (160.5, 120.2, 800.1, 600)))

    def test_locate_target(self):
        lab = label(geometry=geometry(micr_line=None))
        target = json.loads(examples.target(lab, "locate", FIELDS))
        self.assertEqual(list(target), ["micr_line", "amount_numeric", "amount_written"])
        self.assertIsNone(target["micr_line"])
        self.assertEqual(target["amount_numeric"], [750, 333, 875, 375])

    def test_model_boxes_are_checked(self):
        self.assertEqual(crops.parse_box([1, 2, 3, 4]), [1, 2, 3, 4])
        for bad in (None, [1, 2, 3], [3, 2, 1, 4], [1, 2, 3, 1001], ["1", 2, 3, 4], [True, 2, 3, 4], {"x": 1}):
            self.assertIsNone(crops.parse_box(bad), bad)

    def test_overlap_and_iou(self):
        q = [[100, 100], [200, 110], [195, 160], [95, 150]]
        self.assertTrue(crops.overlaps((150, 140, 300, 300), q))
        self.assertFalse(crops.overlaps((0, 0, 90, 300), q))
        self.assertFalse(crops.overlaps((201, 0, 300, 105), q))   # inside the upright box, outside the tilted one
        self.assertFalse(crops.overlaps((0, 0, 10, 10), None))
        self.assertAlmostEqual(crops.iou((0, 0, 10, 10), (5, 0, 15, 10)), 1 / 3)
        self.assertEqual(crops.iou((0, 0, 1, 1), (2, 2, 3, 3)), 0.0)


class TrainingCropTests(unittest.TestCase):
    def test_a_jittered_crop_holds_the_field_and_never_the_other_amount(self):
        # The words sit just below the figures, so wide margins would reach them.
        g = geometry(amount_numeric=quad(900, 440, 1100, 500), amount_written=quad(200, 520, 1000, 570))
        lab = label(geometry=g)
        shrunk = 0
        for task, key in (("amount_numeric_crop", "amount_numeric"), ("amount_written_crop", "amount_written")):
            other = g["boxes"][crops.OTHER_AMOUNT[key]]
            for i in range(300):
                rect = crops.training_rect(lab, task, crops.jitter_rng(0, "c", i, task))
                self.assertTrue(crops.contains(rect, crops.label_box(lab, key)))
                self.assertFalse(crops.overlaps(rect, other))
                full = crops._expand(crops.label_box(lab, key), (crops.MARGIN_X[1],) * 4, g["image_size"])
                shrunk += rect != full
        self.assertGreater(shrunk, 0)

    def test_jitter_is_seeded_by_check_pass_and_task(self):
        lab = label(geometry=GEOMETRY)
        a = crops.training_rect(lab, "micr_crop", crops.jitter_rng(0, "c", 0, "micr_crop"))
        self.assertEqual(a, crops.training_rect(lab, "micr_crop", crops.jitter_rng(0, "c", 0, "micr_crop")))
        self.assertNotEqual(a, crops.training_rect(lab, "micr_crop", crops.jitter_rng(0, "c", 1, "micr_crop")))

    def test_margins_and_the_reading_margin(self):
        lab = label(geometry=GEOMETRY)
        box = crops.label_box(lab, "micr_line")
        h = box[3] - box[1]
        for i in range(200):
            x0, y0, x1, y1 = crops.training_rect(lab, "micr_crop", crops.jitter_rng(0, "m", i, "micr_crop"))
            self.assertTrue(crops.MARGIN_X[0] * h - 1e-6 <= box[0] - x0 <= crops.MARGIN_X[1] * h + 1e-6)
            self.assertTrue(crops.MARGIN_Y[0] * h - 1e-6 <= box[1] - y0 <= crops.MARGIN_Y[1] * h + 1e-6)
        r = crops.reading_rect(box, GEOMETRY["image_size"])
        self.assertAlmostEqual(box[0] - r[0], crops.READING_MARGIN[0] * h)
        self.assertAlmostEqual(box[1] - r[1], crops.READING_MARGIN[1] * h)

    def test_availability(self):
        self.assertTrue(crops.available(label(geometry=GEOMETRY), "micr_crop"))
        plain = label(geometry=geometry(micr_line=None), routing_number=None, account_number=None, check_number=None)
        self.assertFalse(crops.available(plain, "micr_crop"))
        self.assertTrue(crops.available(plain, "locate"))
        self.assertFalse(crops.available(label(geometry=geometry(amount_written=None), amount_written=None),
                                         "amount_written_crop"))
        # A tilted line of words whose upright box reaches the figures: no margin can keep them out.
        tilted = geometry(amount_numeric=quad(900, 440, 1100, 500),
                          amount_written=[[200, 600], [1000, 480], [1000, 530], [200, 650]])
        self.assertFalse(crops.available(label(geometry=tilted), "amount_written_crop"))

    def test_crops_are_scaled_to_about_256_tokens_and_cut_from_the_photo(self):
        photo = Image.new("RGB", (1600, 1200), "white")
        for rect in ((200, 990, 1300, 1050), (1180, 390, 1420, 460), (150, 500, 1050, 590)):
            c = crops.cut(photo, rect)
            tokens = images.visual_tokens(*c.size)
            self.assertTrue(200 <= tokens <= 300, (rect, c.size, tokens))
            self.assertEqual(tokens, crops.crop_tokens(rect))
        tiny = crops.cut(photo, (10, 10, 20, 14))
        self.assertLessEqual(tiny.size[0], 10 * crops.MAX_UPSCALE + 1)
        self.assertIsNone(crops.cut(photo, (10, 10, 12, 30)))

    def test_cut_keeps_the_pixels_of_the_original_photo(self):
        arr = np.zeros((1200, 1600, 3), np.uint8)
        arr[1000:1040, 200:1300] = 255
        c = crops.cut(Image.fromarray(arr), (200, 1000, 1300, 1040))
        self.assertGreater(np.asarray(c).mean(), 250)


class TaskChoiceTests(unittest.TestCase):
    def test_unavailable_tasks_are_redrawn_in_proportion(self):
        n = 20000
        can = lambda m: m != "micr_crop"  # noqa: E731
        counts = collections.Counter(examples.choose_mode(0, f"c{i}", 0, can) for i in range(n))
        self.assertNotIn("micr_crop", counts)
        self.assertAlmostEqual(counts["full"] / n, 0.4 / 0.85, delta=0.015)
        for m in ("locate", "amount_numeric_crop", "amount_written_crop"):
            self.assertAlmostEqual(counts[m] / n, 0.15 / 0.85, delta=0.012)

    def test_an_available_draw_is_kept(self):
        for i in range(500):
            self.assertEqual(examples.choose_mode(3, f"c{i}", 1), examples.choose_mode(3, f"c{i}", 1, lambda m: True))


class MergeTests(unittest.TestCase):
    def full(self, **changes):
        lab = label()
        out = {k: lab[k] for k in FIELDS}
        out.update(changes)
        return json.dumps(out)

    def test_crop_readings_replace_the_whole_photo_readings(self):
        fields, kept = reading.merge(self.full(routing_number="999", amount_numeric="1.00"), {
            "micr_crop": json.dumps({"routing_number": "011000015", "account_number": "123456789", "check_number": "1042"}),
            "amount_numeric_crop": json.dumps({"amount_numeric": "1,250.00"}),
            "amount_written_crop": json.dumps({"amount_written": "one thousand two hundred fifty and 00/100"}),
        })
        self.assertEqual(kept, {})
        self.assertEqual(fields["routing_number"], "011000015")
        self.assertEqual(fields["amount_numeric"], "1,250.00")
        self.assertEqual(fields["amount_written"], "one thousand two hundred fifty and 00/100")
        self.assertEqual(fields["payee"], "Mary  Norman")

    def test_the_whole_photo_reading_stays_when_a_crop_gives_nothing(self):
        fields, kept = reading.merge(self.full(), {
            "micr_crop": json.dumps({"routing_number": "011000015", "account_number": None, "check_number": "1042"}),
            "amount_numeric_crop": "not json",
            "amount_written_crop": None,
        })
        self.assertEqual(kept, {"account_number": "crop reading null", "amount_numeric": "crop reading invalid",
                                "amount_written": "no box"})
        self.assertEqual(fields["account_number"], "123456789")
        self.assertEqual(fields["amount_numeric"], "1,250.00")

    def test_locate_answers(self):
        boxes, valid = reading.parse_locate('{"micr_line": [1, 900, 999, 950], "amount_numeric": null, "amount_written": [5, 5, 4, 9]}')
        self.assertTrue(valid)
        self.assertEqual(boxes, {"micr_line": [1, 900, 999, 950], "amount_numeric": None, "amount_written": None})
        boxes, valid = reading.parse_locate('{"micr_line": [1, 9')
        self.assertFalse(valid)
        self.assertEqual(set(boxes.values()), {None})


class RepetitionTests(unittest.TestCase):
    def test_a_loop_is_caught(self):
        self.assertTrue(reading.repeats([5, 6] + [1, 2, 0] * 8))
        self.assertTrue(reading.repeats([9] * 24))
        self.assertTrue(reading.repeats(list(range(16)) * 4))

    def test_ordinary_answers_are_not(self):
        self.assertFalse(reading.repeats([1, 2, 0] * 7))            # 21 tokens: under the span
        self.assertFalse(reading.repeats([0] * 12 + [3]))           # a long run of zeros in an account number
        self.assertFalse(reading.repeats(list(range(17)) * 3))      # a block longer than 16 tokens
        self.assertFalse(reading.repeats([]))

    def test_the_stopping_criterion_flags_only_looping_rows(self):
        import torch

        from training.generate import StopRepeats

        stop = StopRepeats(prompt_len=2, stop_ids={0})
        ids = torch.tensor([[7, 7] + [1, 2, 3] * 9, [7, 7] + list(range(4, 31)), [7, 7] + [5] * 26 + [0]])
        done = stop(ids, None)
        self.assertEqual(done.tolist(), [True, False, False])
        self.assertEqual(stop.flagged, {0})


if __name__ == "__main__":
    unittest.main()
