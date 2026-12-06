"""Stroke reduction and the pen: one stroke model whatever the source, ink multiplied onto the form."""

import unittest

import cv2
import numpy as np

from checkgen import pen, strokes
from checkgen.seeding import rng
from tests.synthetic import TEST_SEED


def ring(size=128, width=9):
    img = np.full((size, size), 255, np.uint8)
    cv2.circle(img, (size // 2, size // 2), size // 3, 0, width)
    return img


class StrokeTests(unittest.TestCase):
    def test_source_texture_does_not_survive(self):
        binary = ring()
        scanned = cv2.GaussianBlur(binary, (0, 0), 1.5).astype(np.float32)
        scanned = 120 + (scanned / 255) * 110 + rng(TEST_SEED, "paper").normal(0, 6, scanned.shape)
        a = strokes.from_image(binary)
        b = strokes.from_image(np.clip(scanned, 0, 255).astype(np.uint8))
        self.assertAlmostEqual(len(b.segments) / len(a.segments), 1, delta=0.15)
        self.assertAlmostEqual(a.width, b.width, delta=4)
        self.assertAlmostEqual(a.height, b.height, delta=4)

    def test_skeleton_is_thin_and_specks_are_dropped(self):
        img = ring(width=15)
        img[5:8, 5:8] = 0  # a speck
        s = strokes.from_image(img)
        self.assertLess(s.width, 128 - 8)  # the speck is not part of the ink box
        circumference = 2 * np.pi * 128 / 3
        self.assertLess(len(s.segments), 2.5 * circumference)

    def test_dot_survives(self):
        img = np.full((40, 40), 255, np.uint8)
        img[18:22, 18:22] = 0
        self.assertGreaterEqual(len(strokes.from_image(img).segments), 1)


class PenTests(unittest.TestCase):
    def test_ink_is_multiplied_so_lines_show_through(self):
        form = np.ones((40, 40, 3), np.float32)
        form[20] = 0.5                         # a printed line
        alpha = np.zeros((40, 40), np.float32)
        alpha[10:30, 10:30] = 0.8
        p = pen.Pen("blue", (0.1, 0.2, 0.6), "gel", 4, 1.0, 0.0)
        out = form.copy()
        pen.apply_ink(out, alpha, p)
        ink = 1 - 0.8 * (1 - np.array(p.color, np.float32))
        np.testing.assert_allclose(out[15, 15], ink, rtol=1e-6)
        np.testing.assert_allclose(out[20, 15], 0.5 * ink, rtol=1e-6)
        self.assertTrue((out[20, 15] < out[15, 15]).all())

    def test_every_source_gets_the_same_stroke_width(self):
        p = pen.Pen("black", (0, 0, 0), "gel", 6.0, 1.0, 0.0)
        canvas = np.full((200 * pen.SS, 200 * pen.SS), 255, np.uint8)
        pen.draw_segments(canvas, np.array([[[20, 50], [180, 50]], [[20, 150], [180, 120]]], np.float32))
        alpha = pen.ink_alpha(canvas, p, rng(TEST_SEED, "ink"))
        flat_width = alpha[:, 100].sum() - alpha[100:, 100].sum()
        self.assertAlmostEqual(flat_width, 6.0, delta=0.6)
