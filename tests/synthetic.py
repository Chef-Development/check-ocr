"""A synthetic hand for tests: glyphs drawn with Pillow's built-in font, never real handwriting."""

import functools
import string

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from checkgen import strokes

TEST_SEED = "fixed-test-seed-not-the-real-one"
ALL_CHARS = frozenset(string.digits + string.ascii_letters)


@functools.lru_cache(maxsize=None)
def _strokes(text: str, size: int, word: bool) -> strokes.Strokes:
    font = ImageFont.load_default(size=size)
    x0, y0, x1, y1 = font.getbbox(text)
    img = Image.new("L", (x1 - x0 + 20, y1 - y0 + 20), 255)
    ImageDraw.Draw(img).text((10 - x0, 10 - y0), text, font=font, fill=0)
    return strokes.from_image(np.asarray(img), word=word)


class SyntheticHand:
    def __init__(self, letters=ALL_CHARS, vocabulary=(), strings=()):
        self.letters = frozenset(letters)
        self.vocabulary = frozenset(vocabulary)
        self.strings = tuple(strings)

    def glyph(self, ch, r):
        if ch not in self.letters:
            raise KeyError(ch)
        return _strokes(ch, 90, False)

    def word(self, w, r):
        if w not in self.vocabulary:
            raise KeyError(w)
        return _strokes(w, 60, True)

    def digit_string(self, digits, r):
        if digits not in self.strings:
            raise KeyError(digits)
        return _strokes(digits, 60, False)


def full_hand():
    """Every character, a few CVL memo words, and two digit strings."""
    return SyntheticHand(vocabulary={"paper", "computer", "plants", "animals", "steel", "power", "the",
                                     "first", "one", "and", "for", "models", "speed", "years"},
                         strings=("25000", "4179248"))
