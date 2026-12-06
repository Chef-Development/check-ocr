"""The sealed seed, and independent random generators derived from it."""

import hashlib
from pathlib import Path

import numpy as np

from checkgen.index import REPO

SEED_PATH = REPO / "data" / "seal" / "seed.txt"


def load_seed(path=SEED_PATH) -> str:
    """Read the seed that splits.py created. Never creates one and never prints it."""
    seed = Path(path).read_text().strip()
    if not seed:
        raise ValueError(f"{path} is empty")
    return seed


def rng(seed: str, *parts) -> np.random.Generator:
    """A generator that depends only on the seed and the parts, e.g. ("check", set, unit, index)."""
    key = "\x00".join([seed, *map(str, parts)]).encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest(), "big"))


def choice(r: np.random.Generator, items):
    return items[int(r.integers(len(items)))]


def weighted(r: np.random.Generator, table: dict):
    """Pick a key of {key: weight}."""
    keys = list(table)
    w = np.array([table[k] for k in keys], dtype=float)
    return keys[int(r.choice(len(keys), p=w / w.sum()))]
