"""Brief 07's legibility audit: the drawn versions, the loop counts and the remedies. Synthetic
images only: no NIST data, no GPU.
"""

import unittest

import cv2
import numpy as np

from audit import legibility as L
from checkgen import handwriting as hw, strokes


def eight(thick=6, small_loop=False, solid_top=False):
    """A gray 128 x 128 image of an 8: two rings, dark ink on white."""
    img = np.full((128, 128), 255, np.uint8)
    cv2.circle(img, (64, 40), 7 if small_loop else 18, 0, -1 if solid_top else thick)
    cv2.circle(img, (64, 84), 24, 0, thick)
    return img


def ctx(gray, label="8"):
    member = f"synthetic/{label}/{gray.sum()}"
    return {"gray": gray, "label": label, "member": member, "geometry": L.geometry_for(member, "digit")}


class NormalizeTests(unittest.TestCase):
    def test_the_ink_is_fitted_and_centred(self):
        ink = np.zeros((200, 100), np.float32)
        ink[20:180, 40:60] = 1
        out = L.normalize(ink)
        self.assertEqual(out.shape, (L.SIZE, L.SIZE))
        ys, xs = np.nonzero(out > 128)
        self.assertEqual(ys.max() - ys.min() + 1, L.SIZE_FIT)
        self.assertLessEqual(abs((xs.min() + xs.max()) / 2 - (L.SIZE - 1) / 2), 1)

    def test_no_ink_is_blank(self):
        self.assertEqual(L.normalize(np.zeros((10, 10))).max(), 0)


class SplitTests(unittest.TestCase):
    def test_writers_split_by_hash(self):
        writers = [f"{i:04d}" for i in range(2000)]
        share = np.mean([L.fit_writer(w) for w in writers])
        self.assertAlmostEqual(share, L.FIT_SHARE, delta=0.04)
        self.assertEqual([L.fit_writer(w) for w in writers[:50]], [L.fit_writer(w) for w in writers[:50]])


class VersionTests(unittest.TestCase):
    def test_every_version_draws_the_digit(self):
        c = ctx(eight())
        for name, fn in L.VERSIONS.items():
            img = fn(dict(c))
            self.assertEqual(img.shape, (L.SIZE, L.SIZE), name)
            self.assertGreater((img > 128).sum(), 40, name)
            self.assertEqual(L.holes(img >= 128), 2, name)   # an open 8 keeps both loops in every version

    def test_warped_versions_share_their_geometry(self):
        c = ctx(eight())
        a = L.VERSIONS["warp"](dict(c))
        b = L.VERSIONS["warp"](dict(c))
        self.assertTrue(np.array_equal(a, b))

    def test_warp_with_matches_the_generators_warp(self):
        s = strokes.from_image(eight())
        a = hw.warp(s.segments, max(s.width, s.height), np.random.default_rng(5), scale=1.0)   # brief 07's size
        b, extra = L.warp_with(s.segments, [], max(s.width, s.height), np.random.default_rng(5))
        self.assertTrue(np.allclose(a, b, atol=1e-4))
        self.assertEqual(extra, [])


class LoopTests(unittest.TestCase):
    def test_holes(self):
        self.assertEqual(L.holes(strokes.binarize(eight())), 2)
        self.assertEqual(L.holes(strokes.binarize(eight(solid_top=True))), 1)

    def test_the_pinhole_rule_closes_a_small_loop_and_the_remedy_keeps_it(self):
        gray = eight(thick=8, small_loop=True)   # the top loop's hole is under a stroke width square
        mask = strokes.binarize(gray)
        self.assertEqual(L.holes(mask), 2)
        self.assertEqual(len(L.from_image(gray).loops), 1)               # the generator's strokes lose it
        self.assertEqual(len(L.from_image(gray, fill=False).loops), 2)   # without the rule it stays

    def test_solid_parts(self):
        polys, _ = L.solid_parts(eight(solid_top=True))
        self.assertEqual(len(polys), 1)
        self.assertLess(polys[0][:, 1].max(), 45)            # the filled top loop (rows 0 to 37), not the lower ring
        ring = np.full((128, 128), 255, np.uint8)
        cv2.circle(ring, (64, 64), 30, 0, 6)
        self.assertEqual(L.solid_parts(ring)[0], [])

    def test_a_solid_loop_is_drawn_solid(self):
        c = ctx(eight(solid_top=True))
        warp = L.VERSIONS["warp"](dict(c))
        solid = L.VERSIONS["r_solid"](dict(c))
        # The solid top is a dot once thinned; drawn solid it keeps its ink.
        top = slice(0, L.SIZE // 3)
        self.assertGreater((solid[top] > 128).sum(), (warp[top] > 128).sum() * 1.3)


if __name__ == "__main__":
    unittest.main()
