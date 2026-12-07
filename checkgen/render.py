"""Render checks for a set.

Usage:
    python -m checkgen.render --set NAME --out <folder> [--count N] [--per-unit K] [--clean] [--workers K]

Sets (see sets.py): training, calibration, probes, test, development. The
holdout is refused, before any manifest is read, until a later brief enables it.

Checks go unit by unit in manifest order, the set's checks per unit (or
--per-unit), so the first N checks are always the same. Each check is written
as <set>-<unit>-<index>.jpg (or .png with --clean, which skips the camera
step) with a .json label beside it, and all labels are gathered in labels.jsonl.
Letters a writer lacks are borrowed from the donors assigned to this set.
"""

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import cv2

from checkgen import hands, sets
from checkgen.check import make_check
from checkgen.index import REPO
from checkgen.seeding import load_seed

_JOB = {}


def _init():
    cv2.setNumThreads(1)


def check_name(set_name: str, position: int, index: int) -> str:
    return f"{set_name}-{position:04d}-{index:02d}"


def _render(job):
    position, index, variant = job
    c = make_check(_JOB["seed"], _JOB["set"], position, index, _JOB["hands"][position], variant, _JOB["clean"],
                   _JOB["donors"])
    name = check_name(_JOB["set"], position, index)
    out = _JOB["out"]
    (out / f"{name}.{c.extension}").write_bytes(c.encoded)
    text = json.dumps(c.label, ensure_ascii=False)
    (out / f"{name}.json").write_text(text + "\n")
    return name, text


def jobs_for(unit_list, count, per_unit):
    if count > len(unit_list) * per_unit:
        raise ValueError(f"{count} checks need more than the {len(unit_list)} units of the set")
    return [(unit_list[k // per_unit][0], k % per_unit, unit_list[k // per_unit][3]) for k in range(count)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--count", type=int, help="default: every check of the set")
    ap.add_argument("--per-unit", type=int, help="default: the set's checks per unit")
    ap.add_argument("--clean", action="store_true", help="no camera step: the flat check as PNG")
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    ap.add_argument("--index", type=Path, default=REPO / "data" / "index" / "handwriting.csv")
    args = ap.parse_args(argv)
    try:
        spec = sets.spec(args.set)
    except (ValueError, KeyError) as e:
        print(f"error: {e if isinstance(e, ValueError) else f'unknown set {args.set!r}'}", file=sys.stderr)
        return 2

    seed = load_seed()
    per_unit = args.per_unit or spec.per_unit
    manifest = hands.read_manifest(REPO / "data" / "manifests" / f"{spec.manifest}.csv")
    unit_list = sets.set_units(args.set, hands.units(manifest))
    count = len(unit_list) * per_unit if args.count is None else args.count
    jobs = jobs_for(unit_list, count, per_unit)
    t0 = time.time()
    hand_of, donors = hands.load_hands(args.index, manifest, {j[0] for j in jobs},
                                       lends_to=lambda w: sets.donor_set(seed, w) == args.set,
                                       workers=args.workers)
    _JOB.update(seed=seed, set=args.set, clean=args.clean, out=args.out, hands=hand_of, donors=donors)
    args.out.mkdir(parents=True, exist_ok=True)
    t1 = time.time()
    print(f"{args.set}: {len(jobs)} checks from {len({j[0] for j in jobs})} units; "
          f"{len(donors)} donors lend to this set", flush=True)
    results = []
    if args.workers > 1:
        with mp.get_context("fork").Pool(args.workers, initializer=_init) as pool:
            for k, res in enumerate(pool.imap(_render, jobs, chunksize=per_unit), 1):
                results.append(res)
                if k % 500 == 0:
                    print(f"  {k} checks, {k / (time.time() - t1):.2f} per second", flush=True)
    else:
        _init()
        results = [_render(j) for j in jobs]
    t2 = time.time()
    (args.out / "labels.jsonl").write_text("".join(text + "\n" for _, text in sorted(results)))
    rate = len(results) / (t2 - t1)
    print(f"rendered {len(results)} checks with {args.workers} workers in {t2 - t1:.1f} s "
          f"({rate:.2f} checks/s; {rate / args.workers:.2f} per worker); "
          f"loading the writers took {t1 - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
