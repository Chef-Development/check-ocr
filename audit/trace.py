"""Which NIST image each drawn character of a development check came from (brief 07, part 2.3).

A check is re-rendered exactly as checkgen.render renders it, with the generator's own functions
wrapped so that they also record what they do; no draw changes. The re-rendered photo must be
byte-identical to the one in the set, which proves the record is the check's own.

For each hand-printed field the trace holds, character by character, the NIST image used and the
character's strokes as placed on the flat check (300 dpi). The flat inked check and the camera's
homography are kept too, so a character can be cut from the check as drawn.
"""

import contextlib
from pathlib import Path

import numpy as np

from checkgen import camera, hands, handwriting as hw, pen as pen_mod, sets as gsets
from checkgen.check import make_check
from checkgen.index import REPO
from checkgen.seeding import load_seed


class Trace:
    def __init__(self):
        self.glyphs = []       # (ch, archive, member) in draw order; (ch, None, None) for a synthetic hand
        self.lines = []        # [{"text", "glyphs": [(ch, archive, member)], "parts": [segments per character]}]
        self.placed = []       # (line text, x, baseline, xs, ys) per hw.placed call
        self.pen = None
        self.flat = None       # the inked flat check, float RGB
        self.homography = None
        self._in_print = None
        self._last = None

    def field(self, text):
        """The first hand-printed line with this text: its characters with NIST sources and final segments."""
        for line in self.lines:
            if line["text"] == text:
                place = next(p for p in self.placed if p[0] == text)
                _, x, baseline, xs, ys = place
                shift = min(0.0, min(float(s[..., 0].min()) for s in line["parts"])) if line["parts"] else 0.0
                chars, k = [], 0
                glyphs = iter(line["glyphs"])
                for ch in text:
                    if ch == " ":
                        continue
                    segs = line["parts"][k].copy()
                    k += 1
                    segs[..., 0] = x + (segs[..., 0] - shift) * xs
                    segs[..., 1] = baseline + segs[..., 1] * ys
                    src = next(glyphs) if ch not in hw.CODE_MARKS else None
                    source = None if src is None or src[1] is None else src[1:]
                    chars.append({"ch": ch, "source": source, "segments": segs})
                return chars
        return None


@contextlib.contextmanager
def tracing(trace: Trace):
    """Wrap the generator's functions so they also record into trace; every draw is unchanged."""
    saved = {"glyph": hands.Hand.glyph, "compose_print": hw.compose_print, "_place": hw._place,
             "placed": hw.placed, "ink_alpha": pen_mod.ink_alpha, "photograph": camera.photograph}

    def glyph(self, ch, r):
        archive, member = hands._pick(self._vetted()[ch], r)
        trace._last = (archive, member)
        return hands._load(archive, member, False)

    class Recording:
        """The hand compose_print is given, recording each character's source (None for a synthetic hand)."""

        def __init__(self, hand):
            self._hand = hand

        def __getattr__(self, name):
            return getattr(self._hand, name)

        def glyph(self, ch, r):
            trace._last = None
            s = self._hand.glyph(ch, r)
            src = (ch,) + (trace._last or (None, None))
            trace.glyphs.append(src)
            trace._in_print["glyphs"].append(src)
            return s

    def _place(segs, *a, **k):
        out = saved["_place"](segs, *a, **k)
        if trace._in_print is not None:
            trace._in_print["parts"].append(out.copy())
        return out

    def compose_print(text, hand, style, r):
        trace._in_print = {"text": text, "glyphs": [], "parts": []}
        try:
            line = saved["compose_print"](text, Recording(hand), style, r)
        finally:
            trace.lines.append(trace._in_print)
            trace._in_print = None
        return line

    def placed(line, x, baseline, xs, ys):
        trace.placed.append((line.text, float(x), float(baseline), float(xs), float(ys)))
        return saved["placed"](line, x, baseline, xs, ys)

    def ink_alpha(canvas, pen, r, fills=None):
        trace.pen = pen
        return saved["ink_alpha"](canvas, pen, r, fills)

    def photograph(check, r, upside_down_share=None):
        trace.flat = check.copy()
        image, homography, info = saved["photograph"](check, r, upside_down_share)
        trace.homography = homography
        return image, homography, info

    hands.Hand.glyph = glyph
    hw.compose_print, hw._place, hw.placed = compose_print, _place, placed
    pen_mod.ink_alpha, camera.photograph = ink_alpha, photograph
    try:
        yield trace
    finally:
        hands.Hand.glyph = saved["glyph"]
        hw.compose_print, hw._place, hw.placed = saved["compose_print"], saved["_place"], saved["placed"]
        pen_mod.ink_alpha, camera.photograph = saved["ink_alpha"], saved["photograph"]


def load_development(positions, index=REPO / "data" / "index" / "handwriting.csv"):
    """(seed, {position: hand}, donors, {position: variant}) for development units."""
    seed = load_seed()
    manifest = hands.read_manifest(REPO / "data" / "manifests" / "development.csv")
    units = gsets.set_units("development", hands.units(manifest))
    variants = {u[0]: u[3] for u in units}
    hand_of, donors = hands.load_hands(index, manifest, set(positions),
                                       lends_to=lambda w: gsets.donor_set(seed, w) == "development")
    return seed, hand_of, donors, variants


def trace_check(seed, hand_of, donors, variants, position, index, image_path: Path):
    """(Trace, label) for one development check; raises if the re-render differs from the set."""
    t = Trace()
    with tracing(t):
        c = make_check(seed, "development", position, index, hand_of[position], variants[position], False, donors)
    if c.encoded != Path(image_path).read_bytes():
        raise AssertionError(f"re-render of development {position}-{index} differs from {image_path}")
    return t, c.label
