"""Reading the rendered sets this brief may use: training, development and probes.

The test and calibration sets, the holdout and the manifests are never opened here.
"""

import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SETS = REPO / "data" / "sets"
ALLOWED = ("training", "development", "probes")


def check_id(label):
    u = label["unit"]
    return f"{u['set']}-{u['position']:04d}-{u['check']:02d}"


def is_plain_paper(label):
    return label["style"]["family"] == "plain_paper"


def load(name, root=SETS):
    if name not in ALLOWED:
        raise PermissionError(f"set {name!r} is not readable in this brief (allowed: {', '.join(ALLOWED)})")
    folder = Path(root) / name
    rows = []
    with open(folder / "labels.jsonl") as f:
        for line in f:
            label = json.loads(line)
            label["id"] = check_id(label)
            label["image"] = str(folder / f"{label['id']}.jpg")
            rows.append(label)
    return rows


def first_units(rows, n):
    """The checks of the first n units, in manifest order."""
    positions = sorted({r["unit"]["position"] for r in rows})[:n]
    keep = set(positions)
    return [r for r in rows if r["unit"]["position"] in keep]


def one_per_unit(rows):
    """The first check of each unit."""
    return [r for r in rows if r["unit"]["check"] == 0]
