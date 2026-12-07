"""Writers' samples, read from the archives listed in the handwriting index.

A Hand is one check unit's handwriting: the NIST writer's characters, plus the
paired CVL writer's words and, when that writer has them, digit strings. With
a case Bank, a Hand keeps only the letters shapes.vet trusts, so a letter's
shape agrees with its case.

Donors are the NIST writers in no set (they fail the eligibility rule the
splits used). Each donor lends letters to one set only: sets.donor_set
assigns it from the sealed seed and the donor's ID when rendering, and the
assignment is never written down. Tests use synthetic hands with the same
methods instead.
"""

import collections
import csv
import functools
import hashlib
import io
import multiprocessing as mp
import re
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from checkgen import shapes, strokes
from checkgen.index import COLUMNS, REPO, nist_is_eligible

HASHES = REPO / "manifests.sha256"
BANK_CACHE = REPO / "data" / "index" / "case_bank.npz"


class Hand:
    def __init__(self, chars: dict, words: dict = None, digit_strings: dict = None, bank=None):
        self._raw = chars              # character -> [(archive, member, form box)]
        self._words = words or {}      # word -> [(archive, member)]
        self._digits = digit_strings or {}
        self._bank = bank
        self._chars = None

    def _vetted(self) -> dict:
        if self._chars is None:
            entries = [(c, a, m, f) for c, opts in sorted(self._raw.items()) for a, m, f in opts]
            keep = range(len(entries))
            if self._bank is not None:
                samples = [shapes.Sample(c, f, *_describe(a, m)) for c, a, m, f in entries]
                keep = shapes.vet(samples, self._bank)
            chars = collections.defaultdict(list)
            for i in keep:
                c, a, m, _ = entries[i]
                chars[c].append((a, m))
            self._chars = dict(chars)
        return self._chars

    @property
    def letters(self) -> frozenset:
        return frozenset(self._vetted())

    @property
    def vocabulary(self) -> frozenset:
        return frozenset(self._words)

    @property
    def strings(self) -> tuple:
        return tuple(sorted(self._digits))

    def glyph(self, ch: str, r) -> strokes.Strokes:
        return _load(*_pick(self._vetted()[ch], r), False)

    def word(self, word: str, r, marks: bool = False) -> strokes.Strokes:
        return _load(*_pick(self._words[word], r), True, marks)

    def digit_string(self, digits: str, r) -> strokes.Strokes:
        return _load(*_pick(self._digits[digits], r), False)


class Lending:
    """A hand whose missing letters are drawn by donors; everything else is the writer's own."""

    def __init__(self, own, lenders: dict):
        self.own, self.lenders = own, lenders    # lenders: character -> donor hand
        self.letters = own.letters | frozenset(lenders)
        self.vocabulary, self.strings = own.vocabulary, own.strings

    def glyph(self, ch, r):
        return (self.own if ch in self.own.letters else self.lenders[ch]).glyph(ch, r)

    def word(self, w, r, marks=False):
        return self.own.word(w, r, marks)

    def digit_string(self, d, r):
        return self.own.digit_string(d, r)


class Donors:
    """The donors lending to one set, in a fixed order."""

    def __init__(self, hands: dict):
        self._hands = [hands[k] for k in sorted(hands)]

    def __len__(self):
        return len(self._hands)

    def lend(self, needed, r) -> dict:
        """{character: donor hand}. One donor lends every needed letter when one can."""
        needed = set(needed)
        if not needed:
            return {}
        order = [self._hands[i] for i in r.permutation(len(self._hands))]
        for h in order:
            if needed <= h.letters:
                return {c: h for c in needed}
        out = {}
        for c in sorted(needed):
            out[c] = next((h for h in order if c in h.letters), None)
            if out[c] is None:
                raise ValueError(f"no donor of this set has {c!r}")
        return out


def _pick(options, r):
    return options[int(r.integers(len(options)))]


@functools.lru_cache(maxsize=None)
def _archive(path: str) -> zipfile.ZipFile:
    return zipfile.ZipFile(REPO / path)


def _gray(archive: str, member: str) -> np.ndarray:
    with Image.open(io.BytesIO(_archive(archive).read(member))) as im:
        return np.asarray(im.convert("L"))


@functools.lru_cache(maxsize=60_000)
def _load(archive: str, member: str, word: bool, marks: bool = False) -> strokes.Strokes:
    return strokes.from_image(_gray(archive, member), word=word, marks=marks)


def _describe(archive: str, member: str):
    mask = strokes.clean(strokes.binarize(_gray(archive, member)))
    ys, xs = np.nonzero(mask)
    return shapes.describe(mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1])


# ------------------------------------------------------------------ manifests and the index

def read_manifest(path: Path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def units(manifest_rows):
    """NIST units in manifest order: (position, NIST writer, paired CVL writer, variant)."""
    rows = [r for r in manifest_rows if r["dataset"] == "nist_sd19"]
    rows.sort(key=lambda r: int(r["position"]))
    return [(int(r["position"]), r["writer_id"], r["paired_cvl_writer"], r["variant"]) for r in rows]


def sealed_rule(hashes_path: Path = HASHES) -> str:
    """The NIST eligibility rule the sealed splits used, from manifests.sha256."""
    m = re.search(r"^# NIST eligibility rule: ([\w-]+)\.", Path(hashes_path).read_text(), re.M)
    if not m:
        raise ValueError(f"{hashes_path} does not name the eligibility rule")
    return m.group(1)


def scan(index_path: Path, nist: set, cvl: set, digit_writers: set, rule: str, lends_to):
    """One pass over the index (sorted by dataset and writer).

    Returns the samples of the wanted NIST, CVL and digit-string writers, the
    letters of every donor that lends_to(donor) accepts, and the alphabet-box
    letters of all donors (for the case bank).
    """
    chars = collections.defaultdict(lambda: collections.defaultdict(list))
    words = collections.defaultdict(lambda: collections.defaultdict(list))
    digits = collections.defaultdict(lambda: collections.defaultdict(list))
    donors, alphabets = {}, []
    col = {c: i for i, c in enumerate(COLUMNS)}
    current, rows = None, []

    def close_writer():
        counts = collections.Counter(r[col["label"]] for r in rows)
        if current in nist or nist_is_eligible(counts, rule):
            return
        letters = [r for r in rows if r[col["label"]].isalpha()]
        alphabets.append([(r[col["label"]], r[col["archive"]], r[col["member"]], r[col["field"]])
                          for r in letters if r[col["field"]] in ("upper", "lower")])
        if lends_to(current):
            d = collections.defaultdict(list)
            for r in letters:
                d[r[col["label"]]].append((r[col["archive"]], r[col["member"]], r[col["field"]]))
            donors[current] = dict(d)

    with Path(index_path).open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        if next(reader) != COLUMNS:
            raise ValueError("unexpected index columns")
        for row in reader:
            ds, w = row[col["dataset"]], row[col["writer_id"]]
            where = (row[col["archive"]], row[col["member"]])
            if ds == "nist_sd19":
                if w != current:
                    if current is not None:
                        close_writer()
                    current, rows = w, []
                rows.append(row)
                if w in nist:
                    chars[w][row[col["label"]]].append(where + (row[col["field"]],))
            elif ds == "cvl" and w in cvl and row[col["language"]] == "en":
                words[w][row[col["label"]]].append(where)
            elif ds == "cvl_digit_strings" and w in cvl and w in digit_writers:
                digits[w][row[col["label"]]].append(where)
    if current is not None:
        close_writer()
    return chars, words, digits, donors, alphabets


def _describe_all(entries):
    return [_describe(a, m) for _, a, m, _ in entries]


def case_bank(alphabets, workers=1, cache: Path = BANK_CACHE) -> shapes.Bank:
    """The population reference from the donors' alphabet boxes, cached under data/index/."""
    flat = [e for writer in alphabets for e in writer]
    key = hashlib.sha256("\n".join(f"{c} {a} {m} {f}" for c, a, m, f in flat).encode()).hexdigest()
    if cache.exists():
        with np.load(cache) as z:
            if str(z["key"]) == key:
                return shapes.Bank.from_arrays(z["labels"], z["points"])
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            described = pool.map(_describe_all, alphabets, chunksize=8)
    else:
        described = [_describe_all(w) for w in alphabets]
    bank = shapes.Bank.from_writers(
        [[shapes.Sample(c, f, v, h) for (c, _, _, f), (v, h) in zip(w, d)] for w, d in zip(alphabets, described)])
    labels, points = bank.arrays()
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp.npz")
    np.savez(tmp, key=key, labels=labels, points=points)
    tmp.replace(cache)
    return bank


def load_hands(index_path: Path, manifest_rows, positions, lends_to=lambda _: False, workers=1, rule=None):
    """({position: Hand}, Donors) for the given unit positions, streaming the index once.

    Digit strings are used only for a paired CVL writer whose ID is listed among
    the manifest's CVL Digit Strings writers.
    """
    chosen = [u for u in units(manifest_rows) if u[0] in set(positions)]
    digit_writers = {r["writer_id"] for r in manifest_rows if r["dataset"] == "cvl_digit_strings"}
    chars, words, digits, donors, alphabets = scan(
        index_path, {u[1] for u in chosen}, {u[2] for u in chosen}, digit_writers,
        rule or sealed_rule(), lends_to)
    bank = case_bank(alphabets, workers)
    hands = {pos: Hand(dict(chars[n]), dict(words[c]), dict(digits[c]), bank) for pos, n, c, _ in chosen}
    return hands, Donors({w: Hand(d, bank=bank) for w, d in donors.items()})
