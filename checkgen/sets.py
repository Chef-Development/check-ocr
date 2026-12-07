"""The sets this generator renders, and the set each donor lends letters to.

Probes are the last 100 units of the calibration manifest and use the
calibration families. The holdout is refused until a later brief enables it.
"""

import hashlib
from dataclasses import dataclass

from checkgen.amounts import MISMATCH_KINDS, TRAINING_FIGURE_LAYOUTS, TRAINING_MISMATCH_WEIGHTS


@dataclass(frozen=True)
class Spec:
    manifest: str          # the writer-split manifest the units come from
    first: int             # units skipped at the start of the manifest
    count: object          # units used (None: the rest of the manifest)
    per_unit: int          # checks per unit
    mismatch: float        # share of checks (with both amounts) whose amounts differ
    plain_share: float     # share of checks drawn on plain paper, besides the manifest's marked writers
    families: str          # whose template families the set uses
    unseen_share: float    # share of checks written in a format training never sees
    # Brief 06, training only. The defaults are what every set used before, so the evaluation
    # sets render exactly as they did.
    upside_down_share: float = 0.03   # share of photos turned upside down
    mismatch_weights: object = None   # {kind: weight}, or None for an even shuffle of the kinds
    figure_layouts: object = None     # amounts.TRAINING_FIGURE_LAYOUTS, or None for the usual shares
    coined_payee_share: float = 0.0   # share of payees built from random syllables
    word_marks: bool = False          # keep the small separate marks of CVL words (i dots, t bars)

    @property
    def half(self) -> str:
        return "training" if self.families == "training" else "evaluation"


SETS = {
    "training": Spec("training", 0, None, 13, 0.20, 0.10, "training", 0.0, upside_down_share=0.10,
                     mismatch_weights=TRAINING_MISMATCH_WEIGHTS, figure_layouts=TRAINING_FIGURE_LAYOUTS,
                     coined_payee_share=0.2, word_marks=True),
    "calibration": Spec("calibration", 0, 200, 25, 0.05, 0.0, "calibration", 0.10),
    "probes": Spec("calibration", 200, 100, 10, 1.0, 0.0, "calibration", 0.10),
    "test": Spec("test", 0, None, 3, 0.05, 0.0, "test", 0.10),
    "development": Spec("development", 0, None, 3, 0.05, 0.0, "development", 0.10),
}
NOT_ENABLED = ("holdout",)

# Each donor lends to one of these, weighted by how many checks the set needs.
DONOR_SHARES = {"training": 0.5, "calibration": 0.1, "probes": 0.1, "test": 0.1, "development": 0.1,
                "holdout": 0.1}


def spec(set_name: str) -> Spec:
    if set_name in NOT_ENABLED:
        raise ValueError(f"the {set_name} set is not enabled yet")
    return SETS[set_name]


def set_units(set_name: str, units: list) -> list:
    s = spec(set_name)
    return units[s.first:] if s.count is None else units[s.first:s.first + s.count]


def forced_mismatch(set_name: str, ordinal: int):
    """The mismatch kind every probe carries, cycling so the four kinds have equal shares."""
    return MISMATCH_KINDS[ordinal % len(MISMATCH_KINDS)] if spec(set_name).mismatch >= 1 else None


def donor_set(seed: str, donor_id: str) -> str:
    """The one set a donor lends to: a function of the sealed seed and the ID, never stored."""
    digest = hashlib.sha256(f"{seed}\x00donor\x00{donor_id}".encode()).digest()
    u = int.from_bytes(digest[:8], "big") / 2 ** 64
    total = sum(DONOR_SHARES.values())
    for name, share in DONOR_SHARES.items():
        u -= share / total
        if u < 0:
            return name
    return name
