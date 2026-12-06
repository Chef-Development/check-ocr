"""Split writers into holdout, test, development, calibration and training sets.

Usage:
    python -m checkgen.splits [--rule brief] [--digit-strings training-only]

Rules enforced:

* One eligible NIST writer supplies the digits and hand-printed text for a
  group of three checks; the NIST writer is the unit of every set.
* A cursive writer (CVL database) supplies payee and memo words. Each CVL
  writer is in exactly one set and is paired with one or more NIST writers of
  that set.
* No writer ID is in two sets. CVL Digit Strings writers go to training only,
  because the documentation does not say whether they are the CVL database's
  writers (--digit-strings with-cvl makes them follow the CVL writer with the
  same ID instead).

Sealing: the seed is drawn once from the operating system's random source and
kept in data/seal/seed.txt; it is reused if present and never printed. One
manifest per set goes to data/manifests/. manifests.sha256 (committed) holds
only each manifest's SHA-256 and the number of writers in it. The holdout
manifest is hashed in memory before it is written and is never read back.
If manifests.sha256 already records a different holdout hash, the script
stops instead of replacing a sealed holdout (--reseal overrides).

The script prints counts only, never writer IDs.
"""

import argparse
import csv
import hashlib
import io
import os
import random
import secrets
import sys
from pathlib import Path

from checkgen.index import ELIGIBILITY_RULES, REPO, nist_class_counts, nist_is_eligible, read_index

SETS = ["holdout", "test", "development", "calibration", "training"]

# NIST writers (of which plain-paper) and CVL writers per set. Training takes the rest.
DEFAULT_SIZES = {
    "holdout": {"nist": 220, "plain_paper": 20, "cvl": 60},
    "test": {"nist": 180, "plain_paper": 0, "cvl": 50},
    "development": {"nist": 60, "plain_paper": 5, "cvl": 20},
    "calibration": {"nist": 300, "plain_paper": 0, "cvl": 30},
}

DIGIT_STRING_MODES = ("training-only", "with-cvl")
MANIFEST_COLUMNS = ["set", "position", "dataset", "writer_id", "variant", "paired_cvl_writer"]


class SplitError(ValueError):
    pass


# ------------------------------------------------------------------ the seed

def load_or_create_seed(path: Path) -> str:
    """Return the sealed seed, creating it from os.urandom on first use."""
    path = Path(path)
    if path.exists():
        seed = path.read_text().strip()
        if not seed:
            raise SplitError(f"{path} is empty")
        return seed
    path.parent.mkdir(parents=True, exist_ok=True)
    seed = secrets.token_hex(32)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(seed + "\n")
    return seed


def _rng(seed: str, purpose: str) -> random.Random:
    """An independent generator per purpose, so one list's size cannot shift another's draw."""
    digest = hashlib.sha256(f"{seed}\x00{purpose}".encode()).digest()
    return random.Random(int.from_bytes(digest, "big"))


# ------------------------------------------------------------------ writers

def writer_pools(rows, rule="brief"):
    """Eligible NIST writers, CVL writers with English words, CVL Digit Strings writers."""
    if rule not in ELIGIBILITY_RULES:
        raise SplitError(f"unknown eligibility rule {rule!r}")
    counts = nist_class_counts(rows)
    nist = sorted(w for w, c in counts.items() if nist_is_eligible(c, rule))
    cvl = sorted({r[1] for r in rows if r[0] == "cvl" and r[8] == "en"})
    digit = sorted({r[1] for r in rows if r[0] == "cvl_digit_strings"})
    return nist, cvl, digit


def _plain_paper_positions(n: int, k: int):
    """k of n positions, evenly spread, so any prefix of the order holds its share."""
    return {round((i + 1) * n / k) for i in range(k)} if k else set()


def make_splits(rows, seed, sizes=None, rule="brief", digit_strings="training-only"):
    """Return {set name: list of manifest entries (dicts)}."""
    sizes = DEFAULT_SIZES if sizes is None else sizes
    if digit_strings not in DIGIT_STRING_MODES:
        raise SplitError(f"unknown digit-strings mode {digit_strings!r}")
    nist, cvl, digit = writer_pools(rows, rule)
    fixed = [s for s in SETS if s != "training"]
    need_nist = sum(sizes[s]["nist"] for s in fixed)
    need_cvl = sum(sizes[s]["cvl"] for s in fixed)
    if len(nist) < need_nist:
        raise SplitError(f"{len(nist)} eligible NIST writers under rule {rule!r}, "
                         f"but the fixed sets need {need_nist}")
    if len(cvl) < need_cvl:
        raise SplitError(f"{len(cvl)} CVL writers, but the fixed sets need {need_cvl}")
    for s in fixed:
        if not 0 <= sizes[s]["plain_paper"] <= sizes[s]["nist"]:
            raise SplitError(f"{s}: plain-paper count out of range")
        if sizes[s]["nist"] and not sizes[s]["cvl"]:
            raise SplitError(f"{s}: NIST writers need at least one CVL writer to pair with")

    nist_order = nist[:]
    _rng(seed, "nist").shuffle(nist_order)
    cvl_order = cvl[:]
    _rng(seed, "cvl").shuffle(cvl_order)

    nist_sets, cvl_sets, i, j = {}, {}, 0, 0
    for s in fixed:
        nist_sets[s] = nist_order[i:i + sizes[s]["nist"]]
        cvl_sets[s] = cvl_order[j:j + sizes[s]["cvl"]]
        i += sizes[s]["nist"]
        j += sizes[s]["cvl"]
    nist_sets["training"] = nist_order[i:]
    cvl_sets["training"] = cvl_order[j:]
    if nist_sets["training"] and not cvl_sets["training"]:
        raise SplitError("no CVL writers left to pair with the training NIST writers")

    cvl_set_of = {w: s for s, ws in cvl_sets.items() for w in ws}
    out = {}
    for s in SETS:
        plain = _plain_paper_positions(len(nist_sets[s]), sizes.get(s, {}).get("plain_paper", 0))
        entries = []
        for pos, w in enumerate(nist_sets[s], 1):
            entries.append({
                "set": s, "position": pos, "dataset": "nist_sd19", "writer_id": w,
                "variant": "plain_paper" if pos in plain else "standard",
                # CVL writers are reused round-robin inside the set.
                "paired_cvl_writer": cvl_sets[s][(pos - 1) % len(cvl_sets[s])],
            })
        for pos, w in enumerate(cvl_sets[s], 1):
            entries.append({"set": s, "position": pos, "dataset": "cvl", "writer_id": w,
                            "variant": "", "paired_cvl_writer": ""})
        if digit_strings == "training-only":
            ds = digit if s == "training" else []
        else:  # follow the CVL writer with the same ID; unknown IDs go to training
            ds = [w for w in digit if cvl_set_of.get(w, "training") == s]
        for pos, w in enumerate(ds, 1):
            entries.append({"set": s, "position": pos, "dataset": "cvl_digit_strings",
                            "writer_id": w, "variant": "", "paired_cvl_writer": ""})
        out[s] = entries
    check_splits(out, rows, sizes, rule, digit_strings)
    return out


def _namespace(dataset, digit_strings):
    if dataset == "cvl_digit_strings" and digit_strings == "with-cvl":
        return "cvl"
    return dataset


def check_splits(splits, rows, sizes=None, rule="brief", digit_strings="training-only"):
    """Raise SplitError unless every rule holds."""
    sizes = DEFAULT_SIZES if sizes is None else sizes
    nist, cvl, digit = (set(p) for p in writer_pools(rows, rule))
    set_of_person, placed = {}, set()
    for s, entries in splits.items():
        for e in entries:
            key = (e["dataset"], e["writer_id"])
            if key in placed:
                raise SplitError(f"a writer is listed more than once ({s})")
            placed.add(key)
            person = (_namespace(e["dataset"], digit_strings), e["writer_id"])
            if set_of_person.setdefault(person, s) != s:
                raise SplitError(f"a writer is in both {set_of_person[person]} and {s}")
    expect = ({("nist_sd19", w) for w in nist} | {("cvl", w) for w in cvl}
              | {("cvl_digit_strings", w) for w in digit})
    if placed != expect:
        raise SplitError("the sets do not cover exactly the eligible writers")
    for s, entries in splits.items():
        n = [e for e in entries if e["dataset"] == "nist_sd19"]
        c = [e for e in entries if e["dataset"] == "cvl"]
        d = [e for e in entries if e["dataset"] == "cvl_digit_strings"]
        if any(e["writer_id"] not in nist for e in n):
            raise SplitError(f"{s} holds a NIST writer who is not eligible")
        if any(e["writer_id"] not in cvl for e in c):
            raise SplitError(f"{s} holds a CVL writer without English words")
        cvl_here = {e["writer_id"] for e in c}
        if any(e["paired_cvl_writer"] not in cvl_here for e in n):
            raise SplitError(f"{s} pairs a NIST writer with a CVL writer from another set")
        if digit_strings == "training-only" and d and s != "training":
            raise SplitError(f"CVL Digit Strings writers in {s}")
        if s in sizes:
            want = sizes[s]
            plain = sum(e["variant"] == "plain_paper" for e in n)
            if (len(n), plain, len(c)) != (want["nist"], want["plain_paper"], want["cvl"]):
                raise SplitError(f"{s} has {len(n)} NIST ({plain} plain-paper) and {len(c)} CVL "
                                 f"writers, expected {want}")


# ------------------------------------------------------------------ files

def render_manifest(entries) -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
    w.writeheader()
    w.writerows(entries)
    return buf.getvalue().encode("utf-8")


def counts(entries):
    n = [e for e in entries if e["dataset"] == "nist_sd19"]
    return {
        "nist_sd19": len(n),
        "plain_paper": sum(e["variant"] == "plain_paper" for e in n),
        "cvl": sum(e["dataset"] == "cvl" for e in entries),
        "cvl_digit_strings": sum(e["dataset"] == "cvl_digit_strings" for e in entries),
    }


def render_hashes(digests, set_counts, manifest_dir_rel, rule, digit_strings) -> str:
    lines = [
        "# SHA-256 of each writer-split manifest. The manifests stay on the training",
        "# machine (data/ is never committed); only their hashes and sizes are public.",
        f"# NIST eligibility rule: {rule}. CVL Digit Strings: {digit_strings}.",
        "# Writers per set: NIST SD19 (of which plain-paper) / CVL / CVL Digit Strings",
    ]
    for s in SETS:
        c = set_counts[s]
        lines.append(f"# {s}: {c['nist_sd19']} ({c['plain_paper']}) / {c['cvl']} / "
                     f"{c['cvl_digit_strings']}")
    for s in SETS:
        lines.append(f"{digests[s]}  {manifest_dir_rel}/{s}.csv")
    return "\n".join(lines) + "\n"


def sealed_holdout_hash(hashes_path: Path):
    if not hashes_path.exists():
        return None
    for line in hashes_path.read_text().splitlines():
        if line.endswith("/holdout.csv") and not line.startswith("#"):
            return line.split()[0]
    return None


def write_splits(splits, out_dir: Path, hashes_path: Path, rule, digit_strings, reseal=False):
    out_dir = Path(out_dir)
    data = {s: render_manifest(splits[s]) for s in SETS}
    digests = {s: hashlib.sha256(b).hexdigest() for s, b in data.items()}
    sealed = sealed_holdout_hash(Path(hashes_path))
    if sealed and sealed != digests["holdout"] and not reseal:
        raise SplitError("the holdout would change from the sealed one in "
                         f"{hashes_path}; rerun with --reseal only if that is intended")
    out_dir.mkdir(parents=True, exist_ok=True)
    for s in SETS:
        tmp = out_dir / f".{s}.csv.tmp"
        tmp.write_bytes(data[s])
        tmp.replace(out_dir / f"{s}.csv")
    try:
        rel = out_dir.resolve().relative_to(REPO).as_posix()
    except ValueError:
        rel = out_dir.as_posix()
    set_counts = {s: counts(splits[s]) for s in SETS}
    Path(hashes_path).write_text(render_hashes(digests, set_counts, rel, rule, digit_strings))
    return digests, set_counts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--index", type=Path, default=REPO / "data" / "index" / "handwriting.csv")
    ap.add_argument("--seed-file", type=Path, default=REPO / "data" / "seal" / "seed.txt")
    ap.add_argument("--out", type=Path, default=REPO / "data" / "manifests")
    ap.add_argument("--hashes", type=Path, default=REPO / "manifests.sha256")
    ap.add_argument("--rule", choices=sorted(ELIGIBILITY_RULES), default="brief")
    ap.add_argument("--digit-strings", choices=DIGIT_STRING_MODES, default="training-only")
    ap.add_argument("--reseal", action="store_true")
    args = ap.parse_args(argv)

    rows = read_index(args.index)
    nist, cvl, digit = writer_pools(rows, args.rule)
    print(f"eligible NIST writers ({args.rule}): {len(nist)}; CVL writers: {len(cvl)}; "
          f"CVL Digit Strings writers: {len(digit)}")
    seed = load_or_create_seed(args.seed_file)
    try:
        splits = make_splits(rows, seed, rule=args.rule, digit_strings=args.digit_strings)
        _, set_counts = write_splits(splits, args.out, args.hashes, args.rule,
                                     args.digit_strings, reseal=args.reseal)
    except SplitError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for s in SETS:
        print(f"{s}: {set_counts[s]}")
    print(f"wrote {len(SETS)} manifests and {args.hashes.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
