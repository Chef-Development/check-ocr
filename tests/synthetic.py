"""A synthetic hand for tests: glyphs drawn with Pillow's built-in font, never real handwriting."""

import functools
import string

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from checkgen import strokes

TEST_SEED = "fixed-test-seed-not-the-real-one"
ALL_CHARS = frozenset(string.digits + string.ascii_letters)


@functools.lru_cache(maxsize=None)
def _strokes(text: str, size: int, word: bool, marks: bool = False) -> strokes.Strokes:
    font = ImageFont.load_default(size=size)
    x0, y0, x1, y1 = font.getbbox(text)
    img = Image.new("L", (x1 - x0 + 20, y1 - y0 + 20), 255)
    ImageDraw.Draw(img).text((10 - x0, 10 - y0), text, font=font, fill=0)
    return strokes.from_image(np.asarray(img), word=word, marks=marks)


class SyntheticHand:
    def __init__(self, letters=ALL_CHARS, vocabulary=(), strings=()):
        self.letters = frozenset(letters)
        self.vocabulary = frozenset(vocabulary)
        self.strings = tuple(strings)

    def glyph(self, ch, r):
        if ch not in self.letters:
            raise KeyError(ch)
        return _strokes(ch, 90, False)

    def word(self, w, r, marks=False):
        if w not in self.vocabulary:
            raise KeyError(w)
        return _strokes(w, 60, True, marks)

    def digit_string(self, digits, r):
        if digits not in self.strings:
            raise KeyError(digits)
        return _strokes(digits, 60, False)


def full_hand():
    """Every character, a few CVL memo words, and two digit strings."""
    return SyntheticHand(vocabulary={"paper", "computer", "plants", "animals", "steel", "power", "the",
                                     "first", "one", "and", "for", "models", "speed", "years"},
                         strings=("25000", "4179248"))


# ------------------------------------------------------------------ letter shapes for shapes.vet

def glyph_mask(ch: str, size: int = 64, shear: float = 0.0, thick: int = 0) -> np.ndarray:
    """A cropped ink mask of one character in Pillow's font, at a size, slant and stroke weight."""
    font = ImageFont.load_default(size=size)
    img = Image.new("L", (size * 2, size * 2), 255)
    ImageDraw.Draw(img).text((size // 2, size // 4), ch, font=font, fill=0)
    if shear:
        img = img.transform(img.size, Image.AFFINE, (1, shear, -shear * size, 0, 1, 0), fillcolor=255)
    mask = np.asarray(img) < 128
    if thick:
        import cv2
        mask = cv2.dilate(mask.astype(np.uint8), np.ones((thick + 1, thick + 1), np.uint8)) > 0
    ys, xs = np.nonzero(mask)
    return mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def sample(label: str, field: str, shape: str = None, **kw):
    """A shapes.Sample labeled `label` whose ink shows `shape` (by default the label itself)."""
    from checkgen import shapes
    return shapes.Sample(label, field, *shapes.describe(glyph_mask(shape or label, **kw)))


def synthetic_bank(writers: int = 24):
    """A population of synthetic writers' alphabet boxes, varying size, slant and weight."""
    from checkgen import shapes
    out = []
    for k in range(writers):
        kw = dict(size=48 + 3 * k, shear=-0.25 + 0.5 * (k % 7) / 6, thick=k % 3)
        out.append([sample(c, "upper" if c.isupper() else "lower", **kw) for c in string.ascii_letters])
    return shapes.Bank.from_writers(out)


class SyntheticDonors:
    """Donors for tests: hands that have every letter."""

    def __init__(self, count=3):
        self.hands = [SyntheticHand(ALL_CHARS) for _ in range(count)]

    def lend(self, needed, r):
        h = self.hands[int(r.integers(len(self.hands)))]
        return {c: h for c in needed}
