"""Tests for checkgen.splits on a small synthetic index.

They use a fixed test seed and temporary directories only; the real seed,
index and manifests under data/ are never read.
"""

import hashlib
import os
import re
import stat
import tempfile
import unittest
from pathlib import Path

from checkgen import splits as sp
from checkgen.index import DIGITS, LOWER, UPPER

TEST_SEED = "fixed-test-seed-not-the-real-one"
OTHER_SEED = "another-fixed-test-seed"


def nist_writer(wid, digits=5, drop=()):
    rows = []
    for d in DIGITS:
        for k in range(digits - (1 if d in drop else 0)):
            rows.append(("nist_sd19", wid, "digit", d, "a.zip", f"{wid}/d/{d}{k}", "digit", "", "", "hsf_0"))
    for c in UPPER + LOWER:
        if c in drop:
            continue
        kind = "upper" if c in UPPER else "lower"
        rows.append(("nist_sd19", wid, kind, c, "a.zip", f"{wid}/{kind}/{c}", kind, "", "", "hsf_0"))
    return rows


def cvl_writer(wid, english=True):
    rows = [("cvl", wid, "word", "Verweile", "c.zip", f"{wid}-6-0-0", "", "6", "de", "trainset")]
    if english:
        rows += [("cvl", wid, "word", w, "c.zip", f"{wid}-1-0-{i}", "", "1", "en", "trainset")
                 for i, w in enumerate(["one", "and", "only"])]
    return rows


def digit_writer(wid):
    return [("cvl_digit_strings", wid, "digit_string", "25000", "d.zip", f"25000-{wid}-07", "",
             "07", "", "train")]


def synthetic_index(n_nist=900, n_cvl=200, n_digit=120):
    rows = []
    for i in range(n_nist):
        rows += nist_writer(f"{i:04d}")
    # Ineligible NIST writers: one digit short, a missing capital, a missing small letter.
    rows += nist_writer("9001", drop=("7",))
    rows += nist_writer("9002", drop=("Q",))
    rows += nist_writer("9003", drop=("j",))
    for i in range(n_cvl):
        rows += cvl_writer(f"{i + 1:04d}")
    rows += cvl_writer("8888", english=False)  # wrote only the German text
    # Digit-string IDs: most equal CVL IDs, a few do not.
    for i in range(n_digit):
        rows += digit_writer(f"{i + 1:04d}" if i < n_digit - 5 else f"{7000 + i:04d}")
    return rows


INELIGIBLE_NIST = {"9001", "9002", "9003"}
SMALL_SIZES = {
    "holdout": {"nist": 11, "plain_paper": 1, "cvl": 3},
    "test": {"nist": 9, "plain_paper": 0, "cvl": 3},
    "development": {"nist": 6, "plain_paper": 1, "cvl": 2},
    "calibration": {"nist": 4, "plain_paper": 0, "cvl": 2},
}


def ids(entries, dataset):
    return {e["writer_id"] for e in entries if e["dataset"] == dataset}


class SplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = synthetic_index()
        cls.splits = sp.make_splits(cls.rows, TEST_SEED)

    def test_no_writer_in_two_sets(self):
        for dataset in ("nist_sd19", "cvl", "cvl_digit_strings"):
            seen = set()
            for s in sp.SETS:
                here = ids(self.splits[s], dataset)
                self.assertFalse(seen & here, f"{dataset} writer repeated in {s}")
                seen |= here

    def test_set_sizes(self):
        for s, want in sp.DEFAULT_SIZES.items():
            c = sp.counts(self.splits[s])
            self.assertEqual(c["nist_sd19"], want["nist"], s)
            self.assertEqual(c["plain_paper"], want["plain_paper"], s)
            self.assertEqual(c["cvl"], want["cvl"], s)
        train = sp.counts(self.splits["training"])
        self.assertEqual(train["nist_sd19"], 900 - 760)
        self.assertEqual(train["cvl"], 200 - 160)
        self.assertEqual(train["plain_paper"], 0)

    def test_only_eligible_writers(self):
        nist = set().union(*(ids(self.splits[s], "nist_sd19") for s in sp.SETS))
        cvl = set().union(*(ids(self.splits[s], "cvl") for s in sp.SETS))
        self.assertEqual(nist, {f"{i:04d}" for i in range(900)})
        self.assertFalse(nist & INELIGIBLE_NIST)
        self.assertNotIn("8888", cvl)
        self.assertEqual(len(cvl), 200)

    def test_same_seed_same_split(self):
        again = sp.make_splits(synthetic_index(), TEST_SEED)
        for s in sp.SETS:
            self.assertEqual(sp.render_manifest(again[s]), sp.render_manifest(self.splits[s]))

    def test_other_seed_other_split(self):
        other = sp.make_splits(self.rows, OTHER_SEED)
        self.assertNotEqual(sp.render_manifest(other["holdout"]),
                            sp.render_manifest(self.splits["holdout"]))

    def test_pairs_stay_inside_their_set(self):
        for s in sp.SETS:
            cvl = ids(self.splits[s], "cvl")
            paired = {e["paired_cvl_writer"] for e in self.splits[s] if e["dataset"] == "nist_sd19"}
            self.assertLessEqual(paired, cvl)
            if s != "training":
                self.assertEqual(paired, cvl, f"every CVL writer in {s} is used")

    def test_holdout_order_and_plain_paper(self):
        holdout = [e for e in self.splits["holdout"] if e["dataset"] == "nist_sd19"]
        self.assertEqual([e["position"] for e in holdout], list(range(1, 221)))
        plain = [e["position"] for e in holdout if e["variant"] == "plain_paper"]
        self.assertEqual(plain, list(range(11, 221, 11)))
        dev = [e["position"] for e in self.splits["development"]
               if e["dataset"] == "nist_sd19" and e["variant"] == "plain_paper"]
        self.assertEqual(dev, [12, 24, 36, 48, 60])

    def test_digit_strings_training_only(self):
        for s in sp.SETS:
            n = len(ids(self.splits[s], "cvl_digit_strings"))
            self.assertEqual(n, 120 if s == "training" else 0, s)

    def test_digit_strings_with_cvl(self):
        splits = sp.make_splits(self.rows, TEST_SEED, digit_strings="with-cvl")
        cvl_set = {w: s for s in sp.SETS for w in ids(splits[s], "cvl")}
        for s in sp.SETS:
            for w in ids(splits[s], "cvl_digit_strings"):
                self.assertEqual(cvl_set.get(w, "training"), s)
        # The CVL and NIST assignment does not depend on this choice.
        for s in sp.SETS:
            for dataset in ("nist_sd19", "cvl"):
                self.assertEqual(ids(splits[s], dataset), ids(self.splits[s], dataset))

    def test_too_few_writers(self):
        rows = synthetic_index(n_nist=700)
        with self.assertRaises(sp.SplitError):
            sp.make_splits(rows, TEST_SEED)

    def test_rule_changes_eligibility(self):
        splits = sp.make_splits(self.rows, TEST_SEED, sizes=SMALL_SIZES, rule="uppercase")
        nist = set().union(*(ids(splits[s], "nist_sd19") for s in sp.SETS))
        self.assertIn("9003", nist)        # missing a small letter is allowed here
        self.assertNotIn("9002", nist)     # missing a capital is not
        self.assertNotIn("9001", nist)     # nor a digit short

    def test_checker_catches_overlap(self):
        tampered = {s: [dict(e) for e in es] for s, es in self.splits.items()}
        moved = next(e for e in tampered["training"] if e["dataset"] == "nist_sd19")
        tampered["holdout"].append(dict(moved, set="holdout"))
        with self.assertRaises(sp.SplitError):
            sp.check_splits(tampered, self.rows)


class SealTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_seed_created_private_and_reused(self):
        path = self.dir / "seal" / "seed.txt"
        first = sp.load_or_create_seed(path)
        self.assertEqual(len(first), 64)
        self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
        self.assertEqual(sp.load_or_create_seed(path), first)

    def test_hash_file_matches_manifests_and_guards_holdout(self):
        rows = synthetic_index(n_nist=60, n_cvl=20, n_digit=10)
        hashes = self.dir / "manifests.sha256"
        out = self.dir / "manifests"
        splits = sp.make_splits(rows, TEST_SEED, sizes=SMALL_SIZES)
        sp.write_splits(splits, out, hashes, "brief", "training-only")
        text = hashes.read_text()
        listed = {}
        for line in text.splitlines():
            if not line.startswith("#"):
                digest, name = line.split()
                listed[Path(name).name] = digest
        self.assertEqual(sorted(listed), sorted(f"{s}.csv" for s in sp.SETS))
        for name, digest in listed.items():
            self.assertEqual(hashlib.sha256((out / name).read_bytes()).hexdigest(), digest)
        # The committed file carries no writer IDs (4-digit tokens).
        all_ids = {e["writer_id"] for s in sp.SETS for e in splits[s]}
        self.assertFalse(set(re.findall(r"\b\d{4}\b", text)) & all_ids)

        # Rewriting the same split is allowed; a different holdout is refused.
        sp.write_splits(splits, out, hashes, "brief", "training-only")
        other = sp.make_splits(rows, OTHER_SEED, sizes=SMALL_SIZES)
        with self.assertRaises(sp.SplitError):
            sp.write_splits(other, out, hashes, "brief", "training-only")
        sp.write_splits(other, out, hashes, "brief", "training-only", reseal=True)


if __name__ == "__main__":
    unittest.main()
