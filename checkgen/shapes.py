"""Which case a hand-printed letter's shape belongs to, and which of a writer's letters to trust.

NIST labels the alphabet boxes by their prompt, so a writer who printed
capitals in the lowercase box supplies capital shapes under small labels. In
the Constitution box NIST labels a b d e g h l n q r t by their written case
and files c f i j m o p s u v w y under the capital whatever was written, so
those capitals are mostly small letters.

vet() keeps, for each letter class:

* an alphabet-box sample unless the population reference (a Bank of many
  writers' alphabet boxes) is confident it shows the other case. Letters that
  look alike in both cases once cropped (ALIKE) are kept as labeled: either
  shape, drawn at the labeled case's height, reads as that case;
* a Constitution-box sample only when its shape matches the writer's own
  vetted alphabet sample of the labeled case better than the other case's
  (when the alphabet boxes lack either case, the population decides, by
  shape alone). For letters
  whose two cases share a shape, size decides instead: the sample's height is
  compared with the writer's capitals and the writer's small letters.

Heights are measured against the writer's capitals (median height of the
uppercase alphabet box), so writers who write large or small compare alike.
"""

from dataclasses import dataclass

import cv2
import numpy as np

SIZE_LETTERS = frozenset("cimosuvwxz")        # the two cases differ mainly in height
ALIKE = frozenset("ckopsuvwxyz")              # the two cases look alike once cropped to the ink
X_HEIGHT_LETTERS = frozenset("acemnorsuvwxz")
FEATURE_PX = 20
HEIGHT_WEIGHT = 2.0       # weight of log(height / capital height) beside the unit-length shape vector
NEIGHBOURS = 15
REJECT = 0.7              # an alphabet sample goes when this share of its neighbours are the other case
TYPICAL_X_RATIO = 0.69    # median x-height / capital height of the lowercase alphabet boxes
X_RATIO_RANGE = (0.55, 0.8)


@dataclass(frozen=True)
class Sample:
    label: str             # character class
    field: str             # digit | upper | lower | const (the NIST form box)
    vec: np.ndarray        # shape feature, unit length
    height: float          # ink height in source pixels


def describe(mask: np.ndarray):
    """(shape vector, height) of a cropped ink mask: aspect kept, centred, blurred, unit length."""
    h, w = mask.shape
    side = max(h, w)
    sq = np.zeros((side, side), np.float32)
    sq[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = mask
    f = cv2.resize(sq, (FEATURE_PX, FEATURE_PX), interpolation=cv2.INTER_AREA)
    f = cv2.GaussianBlur(f, (0, 0), 0.8).ravel()
    f -= f.mean()
    return f / (np.linalg.norm(f) + 1e-9), float(h)


def cap_height(samples) -> float:
    """Median height of the uppercase alphabet box; falls back to any capital, then to small letters."""
    for pick in (lambda s: s.field == "upper", lambda s: s.label.isupper()):
        hs = [s.height for s in samples if pick(s)]
        if len(hs) >= 3:
            return float(np.median(hs))
    hs = [s.height for s in samples if s.label.isalpha()]
    return float(np.median(hs)) / TYPICAL_X_RATIO if hs else 1.0


def _point(vec, z):
    return np.r_[vec, HEIGHT_WEIGHT * z]


class Bank:
    """The population reference: alphabet-box letters of many writers, by letter and case."""

    def __init__(self, labels, vecs, zs):
        labels = np.asarray(labels)
        points = np.c_[np.asarray(vecs, np.float32), HEIGHT_WEIGHT * np.asarray(zs, np.float32)]
        self._by_letter = {}
        for letter in sorted({c.lower() for c in labels.tolist()}):
            pick = np.char.lower(labels) == letter
            self._by_letter[letter] = (points[pick], np.char.isupper(labels[pick]))

    @classmethod
    def from_writers(cls, writers):
        """writers: iterable of lists of alphabet-box Samples, one list per writer."""
        labels, vecs, zs = [], [], []
        for samples in writers:
            cap = cap_height(samples)
            for s in samples:
                if s.label.isalpha() and s.field in ("upper", "lower"):
                    labels.append(s.label)
                    vecs.append(s.vec)
                    zs.append(np.log(s.height / cap))
        return cls(labels, vecs, zs)

    def arrays(self):
        """Everything needed to rebuild the bank: (labels, points)."""
        labels, points = [], []
        for letter, (p, upper) in self._by_letter.items():
            labels += [letter.upper() if u else letter for u in upper.tolist()]
            points.append(p)
        return np.asarray(labels), np.concatenate(points)

    @classmethod
    def from_arrays(cls, labels, points):
        return cls(labels, points[:, :-1], points[:, -1] / HEIGHT_WEIGHT)

    def p_upper(self, letter: str, vec, z=None) -> float:
        """Share of the nearest population samples of this letter that are capitals.

        Without z (log height over the writer's capital height) only the shape counts.
        """
        points, upper = self._by_letter[letter.lower()]
        if z is None:
            d = ((points[:, :-1] - vec) ** 2).sum(1)
        else:
            d = ((points - _point(vec, z)) ** 2).sum(1)
        k = min(NEIGHBOURS, len(d))
        return float(upper[np.argpartition(d, k - 1)[:k]].mean())


def _x_ratio(samples, z, kept):
    zs = [z[i] for i in kept if samples[i].field == "lower" and samples[i].label in X_HEIGHT_LETTERS]
    ratio = float(np.exp(np.median(zs))) if zs else TYPICAL_X_RATIO
    return float(np.log(np.clip(ratio, *X_RATIO_RANGE)))


def _nearest(points, p):
    return float(((points - p) ** 2).sum(1).min())


def vet(samples, bank: Bank) -> list:
    """Indices of the samples to use. Digits are kept; letters as described in the module doc."""
    cap = cap_height(samples)
    z = [float(np.log(s.height / cap)) for s in samples]
    kept = []
    for i, s in enumerate(samples):
        if not s.label.isalpha():
            kept.append(i)
        elif s.field in ("upper", "lower"):
            if s.label.lower() in ALIKE:
                kept.append(i)
                continue
            p = bank.p_upper(s.label, s.vec, z[i])
            if (1 - p if s.label.isupper() else p) < REJECT:
                kept.append(i)
    refs = {}
    for i in kept:
        if samples[i].label.isalpha():
            refs.setdefault(samples[i].label, []).append(samples[i].vec)
    refs = {c: np.stack(v) for c, v in refs.items()}
    x_ratio = _x_ratio(samples, z, kept)

    for i, s in enumerate(samples):
        if s.field != "const" or not s.label.isalpha():
            continue
        letter, upper = s.label.lower(), s.label.isupper()
        if letter in SIZE_LETTERS:
            looks_upper = abs(z[i]) < abs(z[i] - x_ratio)
            if looks_upper == upper:
                kept.append(i)
            continue
        own, other = refs.get(s.label), refs.get(s.label.swapcase())
        if own is not None and other is not None:
            if _nearest(own, s.vec) < _nearest(other, s.vec):
                kept.append(i)
        elif (bank.p_upper(letter, s.vec) > 0.5) == upper:
            kept.append(i)
    return sorted(kept)
