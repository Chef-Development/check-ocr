"""Brief 08, part 2: compare a re-rendered set's labels with the old render's.

    python -m audit.labels training development probes

The old labels are the copies in runs/08/old-labels/<set>/labels.jsonl. For development and the
probes the twelve fields, amount_cents, date_iso and mismatch must be identical for every check; for
training the same, except the date (date and date_iso). Every other key that differs is counted,
so a change nobody expected shows up.
"""

import collections
import json
import sys

from checkgen.check import FIELDS
from training.sets import REPO, SETS

OLD = REPO / "runs" / "08" / "old-labels"
MUST_MATCH = tuple(FIELDS) + ("amount_cents", "date_iso", "mismatch")
DATE_KEYS = ("date", "date_iso")


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and k in ("style", "camera", "unit", "case", "pen"):
            out.update(flat(v, key + "."))
        else:
            out[key] = v
    return out


def compare(name):
    old = [json.loads(line) for line in open(OLD / name / "labels.jsonl")]
    new = [json.loads(line) for line in open(SETS / name / "labels.jsonl")]
    if [o["unit"] for o in old] != [n["unit"] for n in new]:
        raise AssertionError(f"{name}: the checks are not the same checks in the same order")
    allowed = DATE_KEYS if name == "training" else ()
    broken, differs = collections.Counter(), collections.Counter()
    examples = {}
    for o, n in zip(old, new):
        for k in MUST_MATCH:
            if o[k] != n[k] and k not in allowed:
                broken[k] += 1
                examples.setdefault(k, (o["unit"], o[k], n[k]))
        fo, fn = flat(o), flat(n)
        for k in set(fo) | set(fn):
            if fo.get(k) != fn.get(k):
                differs[k] += 1
    return {"checks": len(old), "must_match_broken": dict(broken), "examples": examples,
            "keys_that_differ": dict(sorted(differs.items(), key=lambda kv: -kv[1]))}


def main(argv=None):
    names = sys.argv[1:] if argv is None else argv
    out = {name: compare(name) for name in names}
    print(json.dumps(out, indent=1, default=str))
    (REPO / "runs" / "08" / "label-comparison.json").write_text(json.dumps(out, indent=1, default=str))
    return 1 if any(v["must_match_broken"] for v in out.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
