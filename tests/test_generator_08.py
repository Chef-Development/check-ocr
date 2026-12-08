"""Brief 08: solid parts drawn solid, marks at their own size, the warp's size, the years.
Synthetic images only: no NIST data, no GPU.
"""

import math
import unittest

import cv2
import numpy as np

from checkgen import dates, handwriting as hw, pen as pen_mod, sets, strokes
from checkgen.check import make_check
from checkgen.seeding import rng
from tests.synthetic import TEST_SEED, SyntheticHand, full_hand


def nine(solid=True, thick=7):
    """A gray 9: a head (filled, or a ring) and a tail."""
    img = np.full((128, 128), 255, np.uint8)
    cv2.circle(img, (60, 40), 20, 0, -1 if solid else thick)
    cv2.line(img, (78, 44), (70, 112), 0, thick)
    return img


def dotted_i(dot=16, thick=6):
    """A gray i whose dot is `dot` pixels across, much wider than the stroke."""
    img = np.full((128, 128), 255, np.uint8)
    cv2.line(img, (64, 50), (64, 118), 0, thick)
    cv2.circle(img, (64, 22), dot // 2, 0, -1)
    return img


def ink_area(segs, fills, pen):
    pts = np.concatenate([segs.reshape(-1, 2)] + [q.reshape(-1, 2) for q in fills])
    d = pts.min(0) - pen.width_px - 3
    w, h = (int(math.ceil(v)) for v in pts.max(0) - d + pen.width_px + 3)
    canvas = np.full((h * pen_mod.SS, w * pen_mod.SS), 255, np.uint8)
    pen_mod.draw_segments(canvas, segs - d)
    filled = np.full_like(canvas, 255)
    pen_mod.draw_fills(filled, [q - d for q in fills])
    return pen_mod.ink_alpha(canvas, pen, np.random.default_rng(0), filled if fills else None)


def plain(width_px):
    return pen_mod.Pen("black", (0, 0, 0), "ballpoint", float(width_px), 1.0, 0.0)


class SolidPartTests(unittest.TestCase):
    def test_a_filled_loop_is_kept_as_a_solid_part(self):
        gray = nine(solid=True)
        s = strokes.from_image(gray)
        self.assertTrue(s.solids)
        self.assertEqual(s.fills, ())                          # a solid part is no mark
        mask = strokes.clean(strokes.binarize(gray))
        ys, xs = np.nonzero(mask)
        mask = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        width = mask.sum() / strokes.thin(mask).sum()
        whole = max(strokes.solid_parts(mask, width), key=cv2.contourArea)
        self.assertGreater(cv2.contourArea(whole), 0.8 * math.pi * 20 ** 2)   # the head's own size
        # The centre region: the head less half a stroke width all round.
        centre = max(s.solids, key=cv2.contourArea)
        self.assertAlmostEqual(cv2.contourArea(centre), math.pi * (20 - width / 2) ** 2,
                               delta=0.2 * math.pi * 20 ** 2)
        pts = np.concatenate(s.solids)
        self.assertGreaterEqual(pts.min(), -1.0)
        self.assertLessEqual(pts[:, 0].max(), s.width + 1)
        self.assertLessEqual(pts[:, 1].max(), s.height + 1)

    def test_plain_strokes_have_no_solid_part(self):
        s = strokes.from_image(nine(solid=False))
        self.assertEqual((s.fills, s.solids), ((), ()))

    def test_a_loop_the_pinhole_rule_closes_is_drawn_solid(self):
        img = np.full((128, 128), 255, np.uint8)
        cv2.circle(img, (60, 40), 9, 0, 9)                  # a ring whose hole is a pinhole
        cv2.line(img, (68, 44), (64, 112), 0, 6)
        s = strokes.from_image(img)
        self.assertEqual(s.loops, ())                        # the pinhole rule closed it ...
        self.assertTrue(s.solids)                            # ... and it is drawn as a blob

    def test_solid_parts_do_not_thin_the_pen(self):
        """A solid part is not a loop: it does not enter the loop record the pen is fitted to."""
        s = strokes.from_image(nine(solid=True))
        segs, solids, fills, _, loop = hw.draw_glyph(s, "9", 50.0, 0.6, 1.0, 0.0, 0.0, 0.0, np.random.default_rng(1))
        self.assertTrue(solids)
        self.assertEqual(loop, math.inf)
        pen = pen_mod.fitted(plain(6.0), 50.0, loop, hw.LOOP_OPEN)
        self.assertEqual(pen.width_px, 6.0)

    def test_the_pen_inks_a_solid_part_like_a_stroke(self):
        """A centre region on the line canvas is filled and grows by half a pen width, as a line does."""
        poly = [np.array([[10, 10], [30, 10], [30, 30], [10, 30]], np.float32)]
        for width in (2.0, 6.0):
            canvas = np.full((40 * pen_mod.SS, 40 * pen_mod.SS), 255, np.uint8)
            pen_mod.draw_fills(canvas, poly)
            alpha = pen_mod.ink_alpha(canvas, plain(width), np.random.default_rng(0))
            side = 20 + 1.0 / pen_mod.SS + width
            self.assertAlmostEqual(float(alpha.sum()), side ** 2 - (4 - math.pi) * (width / 2) ** 2, delta=0.06 * side ** 2)

    def test_the_pen_neither_grows_nor_shrinks_a_fill(self):
        poly = [np.array([[10, 10], [30, 10], [30, 30], [10, 30]], np.float32)]
        empty = np.zeros((0, 2, 2), np.float32)
        thin_ink = ink_area(np.array([[[0, 0], [0, 0]]], np.float32), poly, plain(1.0))
        thick_ink = ink_area(np.array([[[0, 0], [0, 0]]], np.float32), poly, plain(3.0))
        # The filled square is 20 x 20 pixels whatever the pen; only the dot at the origin grows.
        self.assertAlmostEqual(float(thin_ink.sum()), 400, delta=40)
        self.assertAlmostEqual(float(thick_ink.sum()) - float(thin_ink.sum()), math.pi * (1.5 ** 2 - 0.5 ** 2), delta=8)
        self.assertEqual(len(empty), 0)

    def test_the_audit_and_the_generator_share_the_rule(self):
        from audit import legibility as L
        gray = nine(solid=True)
        polys, width = L.solid_parts(gray)
        mask = strokes.clean(strokes.binarize(gray))
        ys, xs = np.nonzero(mask)
        mask = strokes.fill_pinholes(mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1], width)
        ref = strokes.solid_parts(mask, width)
        self.assertEqual(len(polys), len(ref))
        for a, b in zip(polys, ref):
            self.assertTrue(np.array_equal(a, b))


class MarkTests(unittest.TestCase):
    def test_a_dot_keeps_its_size(self):
        s = strokes.from_image(dotted_i(dot=16))
        self.assertTrue(s.fills)
        dot = min(s.fills, key=lambda q: q[:, 1].mean())
        self.assertAlmostEqual(cv2.contourArea(dot), math.pi * 8 ** 2, delta=0.25 * math.pi * 8 ** 2)

    def test_the_drawn_dot_is_as_large_as_the_writer_made_it(self):
        s = strokes.from_image(dotted_i(dot=16))
        segs, solids, fills, _, _ = hw.draw_glyph(s, "i", 60.0, 0.6, 1.0, 0.0, 0.0, 0.0, np.random.default_rng(2),
                                                  warp_scale=0.0)
        self.assertTrue(fills)
        scale = (min(1.0, 0.6 + 0.3)) * 60.0 / s.height
        pen = plain(2.0)
        alpha = ink_area(segs, fills, pen)
        top = alpha[: int(round(16 * scale)) + 4]            # the dot's rows
        self.assertGreater(float(top.sum()), 0.75 * math.pi * (8 * scale) ** 2)
        self.assertGreater(float(top.sum()), 2.5 * math.pi * (pen.width_px / 2) ** 2)   # far more than one pen dot

    def test_strokes_are_no_marks(self):
        img = np.full((128, 128), 255, np.uint8)
        cv2.line(img, (30, 60), (100, 60), 0, 6)
        cv2.line(img, (64, 70), (64, 120), 0, 6)            # a second, long stroke
        s = strokes.from_image(img)
        self.assertEqual((s.fills, s.solids), ((), ()))

    def test_every_set_keeps_the_marks_of_words(self):
        for name in sets.SETS:
            self.assertTrue(sets.spec(name).word_marks, name)


class WarpTests(unittest.TestCase):
    def segs(self):
        r = np.random.default_rng(5)
        return r.uniform(0, 80, (60, 2, 2)).astype(np.float32)

    def test_size_zero_is_no_warp(self):
        s = self.segs()
        self.assertTrue(np.allclose(hw.warp(s, 80, np.random.default_rng(1), scale=0.0), s, atol=1e-4))

    def test_the_draws_do_not_depend_on_the_size(self):
        a, b = np.random.default_rng(1), np.random.default_rng(1)
        hw.warp(self.segs(), 80, a, scale=1.0)
        hw.warp(self.segs(), 80, b, scale=0.25)
        self.assertEqual(a.random(), b.random())

    def test_the_shift_scales_with_the_size(self):
        s = self.segs()
        full = np.abs(hw.warp(s, 80, np.random.default_rng(3), scale=1.0) - s).mean()
        quarter = np.abs(hw.warp(s, 80, np.random.default_rng(3), scale=0.25) - s).mean()
        self.assertAlmostEqual(quarter / full, 0.25, delta=0.08)

    def test_the_default_is_warp_scale(self):
        s = self.segs()
        a = hw.warp(s, 80, np.random.default_rng(4))
        b = hw.warp(s, 80, np.random.default_rng(4), scale=hw.WARP_SCALE)
        self.assertTrue(np.array_equal(a, b))

    def test_fills_move_with_the_strokes(self):
        s = self.segs()
        poly = s[:5, 0, :].copy()                             # points that are also segment ends
        out, polys = hw.warp(s, 80, np.random.default_rng(6), extra=[poly])
        self.assertTrue(np.allclose(polys[0], out[:5, 0, :], atol=1e-4))
        self.assertTrue(np.array_equal(out, hw.warp(s, 80, np.random.default_rng(6))))


class LineTests(unittest.TestCase):
    def test_compose_print_carries_the_fills(self):
        class Hand(SyntheticHand):
            def glyph(self, ch, r):
                return strokes.from_image(nine(solid=True)) if ch == "9" else super().glyph(ch, r)

        style = hw.sample_style(rng(TEST_SEED, "style08"))
        line = hw.compose_print("19.90", Hand(), style, rng(TEST_SEED, "line08"))
        self.assertEqual(len(line.solids), 2)                # one head per 9
        pts = np.concatenate(line.solids)
        self.assertGreaterEqual(pts[:, 0].min(), -1e-3)
        self.assertLessEqual(pts[:, 0].max(), line.width + 1e-3)
        self.assertLessEqual(-pts[:, 1].min(), line.ascent + 1e-3)
        f = hw.placed_fills(line, 100.0, 200.0, 0.9, 0.8, "solids")
        self.assertTrue(np.allclose(f[0][:, 0], 100 + line.solids[0][:, 0] * 0.9))
        self.assertTrue(np.allclose(f[0][:, 1], 200 + line.solids[0][:, 1] * 0.8))

    def test_a_check_inks_its_fills(self):
        """Pillow's i dot is a mark: a check with an i in it has fills, inked and inside the field's box."""
        hand = full_hand()
        r = rng(TEST_SEED, "x")
        self.assertTrue(hw.compose_print("Lilli", hand, hw.sample_style(r), r).fills)
        seen = []
        saved = pen_mod.ink_alpha

        def recording(canvas, pen, r, fills=None):
            seen.append(fills)
            return saved(canvas, pen, r, fills)

        pen_mod.ink_alpha = recording
        try:
            for k in range(6):
                make_check(TEST_SEED, "development", 1, k, hand, clean=True)
        finally:
            pen_mod.ink_alpha = saved
        inked = [f for f in seen if f is not None]
        self.assertTrue(inked)                               # some payee or written amount holds an i
        self.assertTrue(all((f == 0).any() for f in inked))


class YearTests(unittest.TestCase):
    def test_training_years_have_no_gap(self):
        self.assertEqual(dates.YEARS["training"], tuple(range(1990, 2041)))
        self.assertEqual(dates.YEARS["evaluation"], (2026, 2027))


class AuditTests(unittest.TestCase):
    def ctx(self, gray, label):
        from audit import legibility as L
        member = f"synthetic/{label}/{int(gray.sum())}"
        return {"gray": gray, "label": label, "member": member, "geometry": L.geometry_for(member, "digit")}

    def test_the_ceiling_keeps_an_open_loop_and_a_solid_one(self):
        from audit import drawing as D, legibility as L
        ring = D.v_ceiling(self.ctx(nine(solid=False), "9"), 0.25)
        solid = D.v_ceiling(self.ctx(nine(solid=True), "9"), 0.25)
        self.assertEqual(L.holes(ring >= 128), 1)
        self.assertEqual(L.holes(solid >= 128), 0)
        self.assertGreater((solid >= 128).sum(), (ring >= 128).sum())

    def test_the_generator_draws_a_solid_head(self):
        from audit import drawing as D
        from audit import legibility as L
        solid = D.v_gen(self.ctx(nine(solid=True), "9"), 0.25)
        ring = D.v_gen(self.ctx(nine(solid=False), "9"), 0.25)
        self.assertEqual(L.holes(solid >= 128), 0)
        self.assertEqual(L.holes(ring >= 128), 1)
        def head_fill(img):   # the share of the head's box (the rows above the tail) that is ink
            head = img[3:9] >= 128
            xs = np.nonzero(head.any(0))[0]
            return head[:, xs.min():xs.max() + 1].mean()
        self.assertGreater(head_fill(solid), 0.8)              # the head is a blob, not a line
        self.assertLess(head_fill(ring), 0.7)


if __name__ == "__main__":
    unittest.main()
