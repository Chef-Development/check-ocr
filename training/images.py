"""Image size limits, shared by training and generation.

Both models use 16-pixel patches merged 2 x 2, so one visual token covers 32 x 32 pixels. The
processor resizes each image to multiples of 32 with at most MAX_PIXELS pixels, which caps it at
MAX_VISUAL_TOKENS tokens.
"""

import math

from PIL import Image

PATCH = 16
MERGE = 2
TOKEN_SIDE = PATCH * MERGE
MAX_VISUAL_TOKENS = 1280
MAX_PIXELS = MAX_VISUAL_TOKENS * TOKEN_SIDE * TOKEN_SIDE  # 1,310,720
MIN_PIXELS = 65536  # the processors' own minimum, unchanged


def processor_size():
    """The `size` both processors are loaded with (Qwen2VLImageProcessor's pixel limits)."""
    return {"longest_edge": MAX_PIXELS, "shortest_edge": MIN_PIXELS}


def resized(width, height, factor=TOKEN_SIDE, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS):
    """The size the processor gives an image (the same arithmetic as transformers' smart_resize)."""
    h = round(height / factor) * factor
    w = round(width / factor) * factor
    if h * w > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h = max(factor, math.floor(height / beta / factor) * factor)
        w = max(factor, math.floor(width / beta / factor) * factor)
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h = math.ceil(height * beta / factor) * factor
        w = math.ceil(width * beta / factor) * factor
    return w, h


def visual_tokens(width, height):
    w, h = resized(width, height)
    return (w // TOKEN_SIDE) * (h // TOKEN_SIDE)


def load(path):
    with Image.open(path) as im:
        return im.convert("RGB")
