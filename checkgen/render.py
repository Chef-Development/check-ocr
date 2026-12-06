"""Render checks for a set.

Usage:
    python -m checkgen.render --set training --count N --out <folder> [--clean] [--workers K]

Checks go unit by unit in manifest order, --per-unit checks per NIST writer
(default 3), so the first N checks are always the same. Each check is written
as <set>-<unit>-<index>.jpg (or .png with --clean, which skips the camera step)
with a .json label beside it, and all labels are gathered in labels.jsonl.
Only the training set can be rendered: evaluation families are not built yet.
"""

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import cv2

from checkgen import hands
from checkgen.check import make_check
from checkgen.index import REPO
from checkgen.seeding import load_seed

_JOB = {}


def _init():
    cv2.setNumThreads(1)


def _render(job):
    position, index, variant = job
    c = make_check(_JOB["seed"], _JOB["set"], position, index, _JOB["hands"][position], variant, _JOB["clean"])
    name = f"{_JOB['set']}-{position:04d}-{index}"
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
    ap.add_argument("--set", choices=["training"], required=True)
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-unit", type=int, default=3)
    ap.add_argument("--clean", action="store_true", help="no camera step: the flat check as PNG")
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    ap.add_argument("--index", type=Path, default=REPO / "data" / "index" / "handwriting.csv")
    args = ap.parse_args(argv)

    manifest = hands.read_manifest(REPO / "data" / "manifests" / f"{args.set}.csv")
    jobs = jobs_for(hands.units(manifest), args.count, args.per_unit)
    t0 = time.time()
    _JOB.update(seed=load_seed(), set=args.set, clean=args.clean, out=args.out,
                hands=hands.load_hands(args.index, manifest, {j[0] for j in jobs}))
    args.out.mkdir(parents=True, exist_ok=True)
    t1 = time.time()
    if args.workers > 1:
        with mp.get_context("fork").Pool(args.workers, initializer=_init) as pool:
            results = pool.map(_render, jobs, chunksize=args.per_unit)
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
