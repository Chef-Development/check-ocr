"""Brief 04's fixes and set rules, on synthetic glyphs only.

Covers: pens tied to the writing (loops stay open), letters whose shape
disagrees with their case, borrowing instead of mixing cases, the per-letter
warp, plain paper in training, the camera ranges, evaluation-only formats,
families and name halves per set, donors, probes and the holdout refusal.
"""

import re
import unittest
from unittest import mock

import cv2
import numpy as np

from checkgen import camera, casing, check, content, dates, fonts, handwriting as hw, pen, render, sets, shapes
from checkgen import strokes, templates
from checkgen import wordlists as wl
from checkgen.amounts import MISMATCH_KINDS
from checkgen.seeding import rng
from tests.synthetic import ALL_CHARS, TEST_SEED, SyntheticDonors, SyntheticHand, full_hand, sample, synthetic_bank

HAVE_FONTS = all(fonts.font_path(f).exists() for f in fonts.FONTS) and \
    (fonts.FONT_DIR / "gnumicr" / fonts.MICR_FILE).exists()
HANDWRITTEN_TEXT = ["amount_numeric", "amount_written", "date", "payee"]


def enclosed(free: np.ndarray) -> int:
    """Regions of `free` pixels that the rest encloses (4-connected, not reaching the edge)."""
    n, _ = cv2.connectedComponents(np.pad(free, 1, constant_values=1).astype(np.uint8), connectivity=4)
    return n - 2


def ink(segs, p, shape):
    canvas = np.full((shape[0] * pen.SS, shape[1] * pen.SS), 255, np.uint8)
    pen.draw_segments(canvas, segs)
    return canvas, pen.ink_alpha(canvas, p, rng(TEST_SEED, "ink"))


def stroke_holes(canvas):
    """Labels (on the supersampled canvas) of the regions the strokes enclose, and their count."""
    lines = cv2.dilate((canvas == 0).astype(np.uint8), np.ones((2, 2), np.uint8))
    n, labels = cv2.connectedComponents(np.pad(lines == 0, 1, constant_values=1).astype(np.uint8),
                                        connectivity=4)
    return labels[1:-1, 1:-1], n - 2


def open_loops(canvas, alpha):
    """How many of the strokes' loops still have paper showing inside them after inking."""
    labels, n = stroke_holes(canvas)
    paper = cv2.resize((alpha < 0.5).astype(np.uint8), canvas.shape[::-1], interpolation=cv2.INTER_NEAREST)
    return len(set(np.unique(labels[paper > 0]).tolist()) - {0, 1}), n


class PenTiedToWritingTests(unittest.TestCase):
    """Fix 1: thick ink on small writing."""

    def line(self, text, cap):
        style = hw.Style(cap, 0.62, 0.0, 0.2, 0.6, 1.0, 0.0, 0.0, 0.0, 0.0)
        line = hw.compose_print(text, SyntheticHand(), style, rng(TEST_SEED, "loops"))
        return line, hw.placed(line, 20, 20 + line.ascent, 1.0, 1.0)

    def test_an_inked_glyph_keeps_the_holes_its_strokes_enclose(self):
        line, segs = self.line("8Bae0Dqg", 30)
        shape = (int(line.ascent + line.descent) + 40, int(line.width) + 40)
        felt = pen.Pen("black", (0, 0, 0), "felt", 1.0 / 25.4 * 300, 1.0, 0.0)
        canvas, raw = ink(segs, felt, shape)
        kept, loops = open_loops(canvas, raw)
        self.assertGreaterEqual(loops, 9)
        self.assertLess(kept, loops)                       # the 1 mm felt pen closes some loops
        fitted = pen.fitted(felt, line.cap, line.loop_min, hw.LOOP_OPEN)
        _, alpha = ink(segs, fitted, shape)
        self.assertEqual(open_loops(canvas, alpha), (loops, loops))   # the fitted pen keeps every one open

    def test_stroke_stays_under_an_eighth_of_the_capital_height(self):
        r = rng(TEST_SEED, "pens")
        for _ in range(500):
            p = pen.sample_pen(r)
            cap, loop = float(r.uniform(15, 70)), float(r.uniform(2, 40))
            f = pen.fitted(p, cap, loop, hw.LOOP_OPEN)
            self.assertLessEqual(f.width_px, cap / 8 + 1e-9)
            self.assertLessEqual(f.width_px, p.width_px)
            finest = pen.FINEST_MM / 25.4 * 300
            self.assertTrue(f.width_px * hw.LOOP_OPEN <= loop + 1e-6 or f.width_px <= finest + 1e-6)

    def test_cvl_words_grow_until_their_loops_open(self):
        hand = SyntheticHand(vocabulary={"paper", "speed"})
        style = hw.Style(30, 0.6, 0.0, 0.2, 0.6, 1.0, 0.0, 0.0, 0.0, 0.0)
        base = hw.compose_words("paper speed", hand, style, rng(TEST_SEED, "w"))
        thick = hw.compose_words("paper speed", hand, style, rng(TEST_SEED, "w"), pen_px=base.loop_min)
        self.assertGreater(thick.loop_min, base.loop_min)
        self.assertGreaterEqual(thick.loop_min + 1e-6,
                                min(hw.LOOP_OPEN * base.loop_min, hw.WORD_GROWTH * base.loop_min * 0.9))

    def test_pinholes_are_filled_and_loops_measured(self):
        img = np.full((100, 100), 255, np.uint8)
        cv2.circle(img, (50, 50), 30, 0, 6)
        cv2.rectangle(img, (5, 5), (25, 25), 0, -1)
        img[15, 15] = 255                                  # a one-pixel pinhole in a blob
        s = strokes.from_image(img)
        self.assertEqual(len(s.loops), 1)
        self.assertAlmostEqual(s.loops[0], 60, delta=3)


class CaseShapeTests(unittest.TestCase):
    """Fix 2: a letter is used only where its shape agrees with its case."""

    @classmethod
    def setUpClass(cls):
        cls.bank = synthetic_bank()
        kw = dict(size=60, shear=0.1)
        cls.writer = ([sample(c, "upper", **kw) for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
                      + [sample(c, "lower", **kw) for c in "abcdefghijklmopqrstuvwxyz"]
                      + [sample("n", "lower", shape="N", **kw)]           # a capital in the lowercase box
                      + [sample("e", "const", **kw) for _ in range(2)]
                      + [sample("e", "const", shape="E", **kw) for _ in range(2)]   # capitals classed small
                      + [sample("O", "const", **kw) for _ in range(2)]
                      + [sample("O", "const", shape="o", **kw) for _ in range(2)]   # small letters classed capital
                      + [sample("T", "const", shape="t", **kw)])

    def kept(self, samples):
        return [samples[i] for i in shapes.vet(samples, self.bank)]

    def test_alphabet_box_capital_under_a_small_label_is_dropped(self):
        kept = self.kept(self.writer)
        self.assertNotIn("n", {s.label for s in kept})
        self.assertEqual(sum(s.field in ("upper", "lower") for s in kept), 51)

    def test_constitution_box_letters_follow_the_writers_alphabet(self):
        const = [s for s in self.kept(self.writer) if s.field == "const"]
        e_heights = {round(s.height) for s in self.writer if s.label == "e" and s.field == "lower"}
        kept_e = [s for s in const if s.label == "e"]
        self.assertEqual(len(kept_e), 2)
        self.assertTrue(all(round(s.height) in e_heights or s.height < 40 for s in kept_e))
        cap = shapes.cap_height(self.writer)
        kept_o = [s for s in const if s.label == "O"]
        self.assertEqual(len(kept_o), 2)                     # only the capital-sized ones
        self.assertTrue(all(s.height > 0.85 * cap for s in kept_o))
        self.assertNotIn("T", {s.label for s in const})      # a small t classed T goes

    def test_without_a_reference_the_population_decides(self):
        writer = [sample(c, "upper", size=60) for c in "BCDEFGHIJKLMNOPQRSTUVWXYZ"] + \
                 [sample("A", "const", size=60), sample("A", "const", shape="a", size=60)]
        const = [s for s in self.kept(writer) if s.field == "const"]
        self.assertEqual(len(const), 1)


@unittest.skipUnless(HAVE_FONTS, "fonts not fetched")
class BorrowingTests(unittest.TestCase):
    """Fix 3: missing letters come from a donor in the same case; words never mix cases."""

    def test_borrowed_letters_and_no_mixed_words(self):
        lacking = set("ENOTHUDRe")
        hand = SyntheticHand(ALL_CHARS - lacking, full_hand().vocabulary, full_hand().strings)
        donors = SyntheticDonors()
        total = 0
        for i in range(6):
            c = check.make_check(TEST_SEED, "training", 7, i, hand, clean=True, donors=donors)
            lab = c.label
            self.assertNotIn("mixed_case", lab["style"])
            expected = sum(ch in lacking for f in HANDWRITTEN_TEXT if lab[f] for ch in lab[f])
            if lab["style"]["memo_source"] == "nist":
                expected += sum(ch in lacking for ch in lab["memo"])
            self.assertEqual(lab["style"]["borrowed_letters"], expected)
            total += expected
            for f in HANDWRITTEN_TEXT + ["memo"]:
                if lab[f]:
                    self.assertEqual(c.drawn[f], lab[f])
                    self.assertTrue(all(casing.word_case_ok(w) for w in lab[f].split(" ")), lab[f])
                    style = lab["style"]["case"].get(f)
                    if style:
                        self.assertEqual(lab[f], casing.apply(lab[f], style), f)
        self.assertGreater(total, 0)

    def test_no_donors_needed_when_the_writer_has_every_letter(self):
        lab = check.make_check(TEST_SEED, "training", 7, 0, full_hand(), clean=True).label
        self.assertEqual(lab["style"]["borrowed_letters"], 0)


class WarpTests(unittest.TestCase):
    """Fix 4: repeats of one sample differ, a little."""

    def test_each_drawing_differs_slightly(self):
        s = SyntheticHand().glyph("e", None)
        size = max(s.width, s.height)
        a = hw.warp(s.segments, size, rng(TEST_SEED, "warp", 1))
        b = hw.warp(s.segments, size, rng(TEST_SEED, "warp", 2))
        self.assertFalse(np.allclose(a, b))
        for w in (a, b):
            shift = np.abs(w - s.segments).max()
            self.assertGreater(shift, 0.005 * size)
            self.assertLess(shift, 0.15 * size)

    def test_a_sample_without_strokes_passes_through(self):
        empty = np.zeros((0, 2, 2), np.float32)
        self.assertEqual(hw.warp(empty, 10, rng(TEST_SEED, "empty")).shape, (0, 2, 2))

    def test_repeated_letters_in_a_line_differ_in_shape(self):
        style = hw.Style(40, 0.62, 0.0, 0.2, 0.6, 1.0, 0.0, 0.0, 0.0, 0.0)  # no jitter: only the warp
        line = hw.compose_print("ee", SyntheticHand(), style, rng(TEST_SEED, "rep"))
        half = len(line.segments) // 2
        first, second = line.segments[:half], line.segments[half:]
        first = first - first.reshape(-1, 2).min(0)
        second = second - second.reshape(-1, 2).min(0)
        self.assertGreater(np.abs(first - second).max(), 0.3)

    def test_warp_keeps_loops(self):
        img = np.full((80, 80), 255, np.uint8)
        cv2.circle(img, (40, 40), 25, 0, 4)
        s = strokes.from_image(img)
        p = pen.Pen("black", (0, 0, 0), "gel", 3.0, 1.0, 0.0)
        for i in range(20):
            segs = hw.warp(s.segments, 55, rng(TEST_SEED, "keep", i)) + 10
            canvas, alpha = ink(segs, p, (80, 80))
            self.assertEqual(open_loops(canvas, alpha), (1, 1))


class PlainPaperTests(unittest.TestCase):
    """Fix 5: one training check in ten is plain paper; fixed sets keep their marked writers."""

    def test_share(self):
        draws = [check.plain_paper(TEST_SEED, "training", u, i, "standard") for u in range(1, 501) for i in range(13)]
        self.assertAlmostEqual(sum(draws) / len(draws), 0.10, delta=0.012)
        for s in ("calibration", "probes", "test", "development"):
            self.assertFalse(any(check.plain_paper(TEST_SEED, s, u, 0, "standard") for u in range(1, 300)))
            self.assertTrue(check.plain_paper(TEST_SEED, s, 3, 0, "plain_paper"))


class CameraTests(unittest.TestCase):
    """Fix 6: blur, JPEG, neutral surfaces, and a check that may fill 95% of the frame."""

    def test_ranges(self):
        self.assertEqual(camera.CAMERA["jpeg_quality"], (40, 92))
        self.assertEqual(camera.CAMERA["check_fill"][1], 0.95)
        neutral = sum(camera.SURFACES[k] for k in ("white", "grey", "black", "light wood"))
        self.assertAlmostEqual(neutral / sum(camera.SURFACES.values()), 0.5, delta=0.01)
        self.assertLessEqual(camera.CAMERA["defocus_radius_px"][1], 2.5)
        self.assertLessEqual(camera.CAMERA["motion_length_px"][1], 6.5)

    def test_kernels_keep_brightness(self):
        self.assertAlmostEqual(float(camera._disk(1.7).sum()), 1.0, places=5)
        self.assertAlmostEqual(float(camera._line(5.0, 0.7).sum()), 1.0, places=5)

    def test_check_stays_in_frame_when_it_fills_it(self):
        fills = []
        for i in range(300):
            r = rng(TEST_SEED, "place", i)
            W, H = 1600, 1200
            quad, _ = camera._place(r, 1800, 825, W, H)
            self.assertTrue((quad[:, 0] >= 0).all() and (quad[:, 0] <= W).all())
            self.assertTrue((quad[:, 1] >= 0).all() and (quad[:, 1] <= H).all())
            fills.append(np.linalg.norm(quad[1] - quad[0]) / W)
        self.assertGreater(max(fills), 0.9)

    def test_surfaces(self):
        kinds = set()
        for i in range(200):
            img, kind = camera.surface(rng(TEST_SEED, "surface", i), 64, 48)
            self.assertEqual(img.shape, (48, 64, 3))
            self.assertTrue(0 <= img.min() and img.max() <= 1)
            kinds.add(kind)
        self.assertEqual(kinds, set(camera.SURFACES))


class SetTests(unittest.TestCase):
    """Families, name halves, dates, probes, donors and the holdout."""

    def test_family_counts_and_halves(self):
        self.assertEqual(templates.FAMILY_COUNTS, {"training": 40, "development": 5, "test": 10, "calibration": 5})
        for owner in ("development", "test", "calibration"):
            for i in range(templates.FAMILY_COUNTS[owner]):
                fam = templates.family(TEST_SEED, owner, i)
                self.assertEqual(fam.half, "evaluation")
                self.assertTrue(fam.name.startswith(owner + "-"))
                for font in (fam.label_font, fam.name_font, fam.bank_font, fam.number_font):
                    self.assertEqual(fonts.BY_NAME[font].half, "evaluation")
        a = templates.family(TEST_SEED, "test", 0)
        b = templates.family(TEST_SEED, "calibration", 0)
        self.assertNotEqual(a, b)
        with self.assertRaises(ValueError):
            templates.family(TEST_SEED, "holdout", 0)

    @unittest.skipUnless(HAVE_FONTS, "fonts not fetched")
    def test_each_set_uses_its_own_families_and_names(self):
        hand = full_hand()
        eval_only = self.words_only_in("evaluation")
        train_only = self.words_only_in("training")
        for s in sets.SETS:
            owner = sets.SETS[s].families
            first = sets.SETS[s].first + 1
            for u in range(first, first + 3):
                for i in range(2):
                    lab = check.make_check(TEST_SEED, s, u, i, hand, clean=True).label
                    fam = lab["style"]["family"]
                    self.assertTrue(fam == "plain_paper" or fam.startswith(owner + "-"), (s, fam))
                    words = set()
                    for f in ("payee", "payer_name", "payer_address", "bank_name"):
                        if lab[f]:
                            words |= {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z-]*", lab[f])}
                    self.assertFalse(words & (eval_only if s == "training" else train_only), (s, words))
                    year = lab["date_iso"] and int(lab["date_iso"][:4])
                    if year:
                        self.assertEqual(year in (2026, 2027), s != "training", (s, year))

    @staticmethod
    def words_only_in(half):
        other = "training" if half == "evaluation" else "evaluation"
        # closed word classes, and the words content.py builds names with
        shared = wl.BUSINESS_SUFFIXES + wl.STREET_TYPES + wl.BANK_KINDS + ["of and the city bank dr jr apt"]
        mine, theirs = set(), {w.lower() for item in shared for w in item.split()}
        for name in wl.LISTS:
            for item in wl.part(name, half):
                mine |= {w.lower() for w in item.split()}
            for item in wl.part(name, other):
                theirs |= {w.lower() for w in item.split()}
        return mine - theirs

    def test_evaluation_dates_and_training_dates(self):
        r = rng(TEST_SEED, "eval-dates")
        self.assertEqual({dates.sample_date(r, "evaluation").year for _ in range(2000)}, {2026, 2027})
        self.assertLessEqual({2026, 2027}, {dates.sample_date(r, "training").year for _ in range(5000)})  # brief 08

    def test_probes_are_all_mismatched_in_equal_shares(self):
        spec = sets.SETS["probes"]
        kinds = [sets.forced_mismatch("probes", (u - spec.first - 1) * spec.per_unit + i)
                 for u in range(spec.first + 1, spec.first + spec.count + 1) for i in range(spec.per_unit)]
        self.assertEqual(len(kinds), 1000)
        self.assertEqual({k: kinds.count(k) for k in MISMATCH_KINDS}, {k: 250 for k in MISMATCH_KINDS})
        for s in ("training", "calibration", "test", "development"):
            self.assertIsNone(sets.forced_mismatch(s, 5))
        self.assertEqual(sets.SETS["test"].mismatch, 0.05)
        self.assertEqual(sets.SETS["development"].mismatch, 0.05)

    @unittest.skipUnless(HAVE_FONTS, "fonts not fetched")
    def test_probe_checks_carry_their_kind(self):
        hand = full_hand()
        for i in range(4):
            lab = check.make_check(TEST_SEED, "probes", 201, i, hand, clean=True).label
            self.assertEqual(lab["mismatch"], MISMATCH_KINDS[i])
            self.assertIsNotNone(lab["amount_written"])

    def test_donor_goes_to_exactly_one_set_and_the_seed_fixes_it(self):
        ids = [f"{k:04d}" for k in range(4000)]
        first = [sets.donor_set(TEST_SEED, w) for w in ids]
        self.assertEqual(first, [sets.donor_set(TEST_SEED, w) for w in ids])
        self.assertTrue(set(first) <= set(sets.DONOR_SHARES))
        for name, share in sets.DONOR_SHARES.items():
            self.assertAlmostEqual(first.count(name) / len(ids), share / sum(sets.DONOR_SHARES.values()),
                                   delta=0.03)
        other = [sets.donor_set(TEST_SEED + "x", w) for w in ids]
        self.assertNotEqual(first, other)

    def test_donors_lend_from_one_writer_when_they_can(self):
        from checkgen.hands import Donors
        donors = Donors({"a": SyntheticHand(ALL_CHARS - {"E"}), "b": SyntheticHand(ALL_CHARS - {"Q"}),
                         "c": SyntheticHand(ALL_CHARS)})
        for i in range(30):
            lent = donors.lend({"E", "Q"}, rng(TEST_SEED, "lend", i))
            self.assertEqual(len({id(h) for h in lent.values()}), 1)
            self.assertEqual(set(lent), {"E", "Q"})

    def test_unseen_format_share(self):
        for s, spec in sets.SETS.items():
            self.assertEqual(spec.unseen_share, 0.0 if s == "training" else 0.10)

    def test_holdout_is_refused(self):
        with self.assertRaises(ValueError):
            sets.spec("holdout")
        with self.assertRaises(ValueError):
            check.make_check(TEST_SEED, "holdout", 1, 0, full_hand(), clean=True)
        with mock.patch.object(render.hands, "read_manifest", side_effect=AssertionError("manifest read")), \
                mock.patch.object(render, "load_seed", side_effect=AssertionError("seed read")):
            self.assertEqual(render.main(["--set", "holdout", "--out", "unused"]), 2)


class PrintSheetTests(unittest.TestCase):
    """The development print file: one unit per Letter page, checks at true size, nothing on a check."""

    def test_layout_true_size_and_inside_the_page(self):
        from checkgen import printsheet as ps
        for sizes in ([(1800, 825)] * 3, [(2550, 1050), (1800, 825), (2550, 1050)], [(1800, 825), (2550, 1050), (1800, 825)]):
            boxes = ps.layout(sizes)
            for (w_px, h_px), (x, y, w, h) in zip(sizes, boxes):
                self.assertAlmostEqual(w, w_px / 300 * 72)       # true size at 300 dpi
                self.assertAlmostEqual(h, h_px / 300 * 72)
                self.assertGreaterEqual(x, -1e-9)
                self.assertLessEqual(x + w, ps.PAGE_PT[0] + 1e-9)
                self.assertGreaterEqual(y, -1e-9)
                self.assertLessEqual(y + h, ps.PAGE_PT[1] - ps.TOP_BAND_PT + 1e-9)
            for (_, y0, _, _), (_, y1, _, h1) in zip(boxes, boxes[1:]):
                self.assertGreater(y0, y1 + h1)                   # stacked without overlap
            self.assertGreater(boxes[-1][1], 0)                     # a gap below the last check too

    def test_pdf_pages_and_cut_lines_outside_the_checks(self):
        import json
        import tempfile
        from pathlib import Path
        from PIL import Image
        from checkgen import printsheet as ps
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            labels = []
            for pos in (1, 2):
                for i in range(3):
                    Image.new("RGB", (1800, 825), (240, 240, 230)).save(src / f"development-{pos:04d}-{i:02d}.png")
                    labels.append(json.dumps({"unit": {"set": "development", "position": pos, "check": i}}))
            (src / "labels.jsonl").write_text("\n".join(labels) + "\n")
            out = src / "print.pdf"
            self.assertEqual(ps.build(src, out), 2)
            data = out.read_bytes()
            self.assertTrue(data.startswith(b"%PDF-1.4") and data.rstrip().endswith(b"%%EOF"))
            self.assertEqual(data.count(b"/Type /Page "), 2)
            for x, y, w, h in ps.layout([(1800, 825)] * 3):
                cut = f"{x - ps.CUT_OFFSET_PT:.3f} {y - ps.CUT_OFFSET_PT:.3f}".encode()
                self.assertIn(cut, data)


if __name__ == "__main__":
    unittest.main()
