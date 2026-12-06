"""Writers' samples, read from the archives listed in the handwriting index.

A Hand is one check unit's handwriting: the NIST writer's characters, plus the
paired CVL writer's words and, when that writer has them, digit strings.
Tests use synthetic hands with the same methods instead.
"""

import collections
import csv
import functools
import io
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from checkgen import strokes
from checkgen.index import COLUMNS, REPO


class Hand:
    def __init__(self, chars: dict, words: dict, digit_strings: dict):
        self._chars = chars            # character -> [(archive, member)]
        self._words = words            # word -> [(archive, member)]
        self._digits = digit_strings   # digit string -> [(archive, member)]

    @property
    def letters(self) -> frozenset:
        return frozenset(self._chars)

    @property
    def vocabulary(self) -> frozenset:
        return frozenset(self._words)

    @property
    def strings(self) -> tuple:
        return tuple(sorted(self._digits))

    def glyph(self, ch: str, r) -> strokes.Strokes:
        return _load(*_pick(self._chars[ch], r), False)

    def word(self, word: str, r) -> strokes.Strokes:
        return _load(*_pick(self._words[word], r), True)

    def digit_string(self, digits: str, r) -> strokes.Strokes:
        return _load(*_pick(self._digits[digits], r), False)


def _pick(options, r):
    return options[int(r.integers(len(options)))]


@functools.lru_cache(maxsize=None)
def _archive(path: str) -> zipfile.ZipFile:
    return zipfile.ZipFile(REPO / path)


@functools.lru_cache(maxsize=60_000)
def _load(archive: str, member: str, word: bool) -> strokes.Strokes:
    with Image.open(io.BytesIO(_archive(archive).read(member))) as im:
        gray = np.asarray(im.convert("L"))
    return strokes.from_image(gray, word=word)


def read_manifest(path: Path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def units(manifest_rows):
    """NIST units in manifest order: (position, NIST writer, paired CVL writer, variant)."""
    rows = [r for r in manifest_rows if r["dataset"] == "nist_sd19"]
    rows.sort(key=lambda r: int(r["position"]))
    return [(int(r["position"]), r["writer_id"], r["paired_cvl_writer"], r["variant"]) for r in rows]


def load_hands(index_path: Path, manifest_rows, positions):
    """{position: Hand} for the given unit positions, streaming the index once.

    Digit strings are used only for a paired CVL writer whose ID is listed among
    the manifest's CVL Digit Strings writers.
    """
    chosen = [u for u in units(manifest_rows) if u[0] in set(positions)]
    nist = {u[1] for u in chosen}
    cvl = {u[2] for u in chosen}
    digit_writers = {r["writer_id"] for r in manifest_rows if r["dataset"] == "cvl_digit_strings"}
    chars = collections.defaultdict(lambda: collections.defaultdict(list))
    words = collections.defaultdict(lambda: collections.defaultdict(list))
    digits = collections.defaultdict(lambda: collections.defaultdict(list))
    col = {c: i for i, c in enumerate(COLUMNS)}
    with Path(index_path).open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        if next(reader) != COLUMNS:
            raise ValueError("unexpected index columns")
        for row in reader:
            ds, w = row[col["dataset"]], row[col["writer_id"]]
            where = (row[col["archive"]], row[col["member"]])
            if ds == "nist_sd19" and w in nist:
                chars[w][row[col["label"]]].append(where)
            elif ds == "cvl" and w in cvl and row[col["language"]] == "en":
                words[w][row[col["label"]]].append(where)
            elif ds == "cvl_digit_strings" and w in cvl and w in digit_writers:
                digits[w][row[col["label"]]].append(where)
    return {pos: Hand(dict(chars[n]), dict(words[c]), dict(digits[c])) for pos, n, c, _ in chosen}
