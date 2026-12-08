# Report 08: legible drawing and retraining

All numbers come from the training, development and probe sets. **They are development results, not test results.** The test, calibration and holdout manifests were not read. The test and calibration sets are deleted, and the renderer still refuses the holdout.

## Result

- **The generator draws digits about three times more legibly.** Brief 07's audit classifier reads the generator's digits with 0.48% error, against 1.40% before; NIST's own images give 0.26%. Capitals and lowercase recover about two thirds of their loss against the NIST originals. The gate passes on all three:

  | | Digits | Capitals | Lowercase |
  |---|---|---|---|
  | Gate | ≥ 99.2% | ≥ 97.0% | ≥ 91.0% |
  | **Generator, warp ¼** | **99.52%** | **97.94%** | **93.42%** |
  | Ceiling: the writer's own ink, placed the same way | 99.74% | 98.38% | 94.23% |
  | Brief 07 generator | 98.60% | 97.01% | 91.03% |

- **The expectation held on all three counts** (development, mode D):

  | | Expected | Report 07 | Old adapter, new render | **New adapter** |
  |---|---|---|---|---|
  | Figures read from the crop | well above 87.9% | 87.9% | 95.8% | **96.4%** |
  | Honest checks sent to review for their amounts, of 171 | below 20 | 20 | 12 | **9** |
  | Primary measure, of 165 | above 156 | 156 | 160 | **160** |

- **Most of the gain comes from the drawing, not the training.** Brief 06's adapter, unchanged, already reaches 160 on the re-rendered checks. Retraining adds the rest:
  - honest reviews fall from 12 to 9;
  - 3 more checks pass, still none with an error (134 of 165);
  - on the probes, misreads that make the two amounts disagree fall from 141 to 69 of 1,000. No probe slips through (report 07: 1).
- **What is left on development.** The new adapter gets 14 fields wrong on the error sheets, against 31 in report 07:

  | Cause | Fields |
  |---|---|
  | Characters the generator still draws unreadable (report 07: 15) | 5 |
  | NIST characters already ambiguous | 4 |
  | Blurred MICR lines | 5 |
  | Readable but misread (report 07: 8) | 0 |

- **Speed is not comparable this time.** A GPU job from another project ran while the new adapter read development and part of the probes. Every step of that run was about 1.6 times slower with the same token counts (see [Speed](#speed)).
- **Tests:** `python -m unittest`: 226 tests, **OK** (205 from earlier briefs, 21 new). Nothing was installed.

## Part 1: the generator

### What changed in `checkgen/`

- **Solid parts are drawn solid** (`strokes.solid_parts`, `Strokes.solids`).
  - **The rule:** ink deeper than 0.75 stroke widths from its edge, grown back to the edge, is a solid part when it covers at least 2 stroke widths squared. This is report 07's remedy. The audit now calls the same function (`audit.legibility.solid_parts` calls `strokes.solid_parts`), so the two cannot drift apart.
  - **What is stored:** each part's centre region, the part of it deeper than half a stroke width. It is filled on the line canvas before the pen inks it, so the pen draws it like a stroke and the drawn blot is the centre region plus the pen's own width. A heavy writer's blot drawn with a thin pen stays in proportion to that pen's strokes.
  - **The pinhole rule is kept.** Holes smaller than a stroke width squared are still filled before thinning. A loop that rule closes now comes out as a solid part instead of a line.
  - **Pen fitting ignores solid parts.** The pen is fitted to the loops the skeleton still has (`Strokes.loops`, unchanged): thin enough to keep the smallest open loop open. A solid part has no hole to keep open, so it adds no limit, and it does not count as a loop. Report 07 suggested counting solid parts in the loop record. That would have made a whole check's pen thinner to protect a hole that is drawn filled anyway.
- **Separate marks keep their size** (`strokes.mark_parts`, `Strokes.fills`).
  - Every separate part but the largest that spans at most 2.5 stroke widths is a mark: an i or j dot, the dot of a "!", or a speck the cleaning kept.
  - It is filled as its own outline at the writer's size, on a canvas of its own. The pen does not thicken it (`pen.ink_alpha(..., fills=)`).
  - Thinned, a dot was one point drawn one pen width across.
  - Cursive words keep `with_marks` in every set; it was on in training only.
- **The warp is a quarter of brief 07's** (`handwriting.WARP_SCALE = 0.25`), measured below. Every size in `WARP` is scaled together. The random draws do not depend on the scale, so a check keeps the same draws at every size.
- **Training dates run 1990–2040 with no gap** (`dates.YEARS["training"]`). Development and probes keep 2026–2027.
- **The writer-weight first pass.** The first version drew each solid part as its whole outline at the writer's own weight, which is how report 07's remedy drew it. It passed the gate (the `wgen` rows below). The gate sheets then showed heavy writers' blots dwarfing a thin pen's strokes. The 8 of 0019-00 and 0027-01, the 6 of 0029-02 and the 2 of 0011-00 were blots three times the stroke width, swallowing the character. That is the "blob that swallows a character" the brief asked about. It was replaced by the centre region inked by the pen. All gate numbers and sheets below are for the final version.

The brief 07 audit (`audit.legibility`) keeps brief 07's warp (`scale=1.0`), so its own numbers are reproducible.

**Tests:** 21 new tests in `tests/test_generator_08.py`:

- solid parts are found, and a closed loop becomes solid;
- the centre region is smaller than the part;
- solid parts do not thin the pen, and the pen inks a solid part like a stroke;
- marks are not changed by the pen width, a dot keeps its size and is drawn large, strokes are never marks;
- every set keeps marks;
- warp scale 0 is no warp, and the draws are shared across scales;
- lines and checks carry solid parts and marks;
- training years span 1990–2040 and evaluation years are unchanged;
- the generator draws a filled 9 head solid and the ceiling keeps holes.

Older tests that pinned the years or the warp were updated. `python -m unittest`: **226 tests, OK.**

### The warp size

Every NIST character of the training writers is drawn and read by brief 07's audit classifier, in the same writer split, at 1, ½, ¼ and 0 times brief 07's warp (`audit/drawing.py`; `runs/08/legibility/tables.md`). The draws use solid parts and marks, the generator's own `draw_glyph`, `pen.fitted` and `ink_alpha`, and a plain 0.38 mm pen. The cells show the mean of 4 seeds with each seed's accuracy:

| Version | Digits | Capitals | Lowercase |
|---|---|---|---|
| NIST original | 99.74% (99.74, 99.72, 99.76, 99.75) | 98.40% (98.42, 98.39, 98.44, 98.35) | 94.50% (94.54, 94.54, 94.59, 94.34) |
| Brief 07 generator, warp 1 (report 07) | 98.60% | 97.01% | 91.03% |
| **warp 1** | 99.36% (99.38, 99.36, 99.36, 99.36) | 97.41% (97.40, 97.41, 97.51, 97.31) | 92.70% (92.62, 92.76, 92.75, 92.68) |
| **warp ½** | 99.49% (99.47, 99.49, 99.47, 99.50) | 97.85% (97.75, 97.84, 97.90, 97.90) | 93.22% (93.18, 93.32, 93.21, 93.18) |
| **warp ¼ (chosen)** | **99.52%** (99.53, 99.48, 99.54, 99.52) | **97.94%** (97.87, 97.98, 98.00, 97.91) | **93.42%** (93.54, 93.45, 93.35, 93.34) |
| **warp 0** | 99.54% (99.54, 99.52, 99.55, 99.55) | 97.94% (97.89, 97.95, 97.96, 97.96) | 93.60% (93.70, 93.68, 93.57, 93.45) |
| writer-weight solids, warp 1 | 99.32% | 97.34% | 92.54% |
| writer-weight solids, warp ½ | 99.46% | 97.83% | 93.08% |
| writer-weight solids, warp ¼ | 99.50% | 97.88% | 93.36% |
| writer-weight solids, warp 0 | 99.53% | 97.86% | 93.52% |

**The choice.** The rule is the largest size within 0.10 points of size 0 on digits and 0.30 on capitals and lowercase.

| Warp | Digits below 0 | Capitals below 0 | Lowercase below 0 | Passes |
|---|---|---|---|---|
| 1 | 0.18 | 0.53 | 0.90 | no |
| ½ | 0.05 | 0.09 | **0.38** | no (lowercase) |
| **¼** | 0.02 | 0.00 | 0.18 | **yes** |

The writer-weight pass gave the same choice: ½ missed lowercase by 0.14 points (0.44 below size 0).

The writer-weight warp-1 row (99.32%) matches report 07's measure of its remedy (99.31%), so the audit is reproduced. Drawing solids with the pen instead of at writer weight costs nothing on the classifier: it is 0.02 to 0.06 points better at every size.

### The gate

| | Digits | Capitals | Lowercase |
|---|---|---|---|
| Gate | ≥ 99.2% | ≥ 97.0% | ≥ 91.0% |
| **Generator at warp ¼** | **99.52%** | **97.94%** | **93.42%** |
| Ceiling at warp ¼ (cleaned ink mask, same placement, slant and warp) | 99.74% (99.74, 99.74, 99.73, 99.74) | 98.38% (98.44, 98.40, 98.42, 98.28) | 94.23% (94.25, 94.32, 94.29, 94.07) |
| NIST original | 99.74% | 98.40% | 94.50% |
| Brief 07 generator | 98.60% | 97.01% | 91.03% |

**The gate passes on all three.**

- **Digit error falls from 1.40% to 0.48%.** The ceiling is 0.26%, the same as the NIST originals, so the warp itself costs digits nothing measurable. What remains is thinning and the pen: 0.22 points, against brief 07's 1.14.
- **Capitals** sit 0.44 points below the ceiling and **lowercase** 0.81 below it.
- The digit confusions that still grow most against the originals (test errors, version / original):
  - 6→1: 14 / 0;
  - 1→7: 15 / 2;
  - 4→9: 13 / 3;
  - 9→7: 12 / 3.

  At brief 07's warp 4→9 was 26.
- **Lowercase** is led by i→l (103 against 42 on originals). 860 of the 1,374 NIST lowercase i's in the training writers' samples have no dot in the image at all, so there is nothing to draw (see marks below).

**How often the new parts are used** (`python -m audit.drawing counts`, all samples of the training writers):

| | Samples | With a solid part | With a mark |
|---|---|---|---|
| Digits | 178,937 | 72,704 (41%) | 1,195 |
| Capitals | 36,650 | 14,924 (41%) | 292 |
| Lowercase | 36,548 | 13,823 (38%) | 1,252 |

Most solid parts are a short thick stretch of stroke, drawn a little heavier, not a blot.

The loops the pinhole rule closes are the cases that change the reading. Each row counts the samples with fewer skeleton loops than the digit needs, then how many of those are drawn with a solid part:

| Digit | Fewer loops than it needs | ... drawn with a solid part |
|---|---|---|
| 0 | 1,651 | 476 |
| 6 | 7,122 | 5,072 |
| 8 | 7,646 | 6,901 |
| 9 | 4,349 | 2,266 |

The rest have a loop left open by the writer. They are drawn as the writer wrote them, and no borrowed digit replaces them.

A check of the gap between solids and loops: on 6,000 random digit samples, no solid part's filled outline covers more than 4 pixels that are not ink after the pinhole rule. Solid parts never fill a hole the generator keeps.

### Report 07's development errors, redrawn

`python -m audit.gate trace` re-renders report 07's 27 development error checks with both generators and records every drawn character and its NIST source. `python -m audit.gate sheets` writes `runs/08/gate/figures-1..4.jpg` and `words-1..2.jpg`. Each shows the old and new crops at the model's mode-D box, and for each digit the NIST source, the old drawing and the new one.

The 15 generator fields and the two extra characters, judged by eye:

Report 07 judged every one of these unreadable as drawn.

| Check, field | Character | New drawing | Readable now |
|---|---|---|---|
| 0005-02 figures | 9 | filled, elongated head (old: a bare stroke, read as 1) | yes |
| 0019-00 figures | 9s | heads kept | yes |
| 0019-00 figures | 8 | a blot, like its source | marginal |
| 0027-00 figures | 9 | head kept | yes |
| 0027-01 figures | 9 | head kept | yes |
| 0027-01 figures | 8 | a blot, like its source | marginal |
| 0052-01 figures | 9 | head kept | yes |
| 0052-02 figures | 9 | head kept | yes |
| 0034-02 figures | 8 | loops kept | yes |
| 0029-02 figures | 6 | lobe kept | yes |
| 0035-02 figures | 6 | small lobe | marginal yes |
| 0005-01 figures | 4 | filled triangle, like its source | yes, marginal |
| 0015-01 figures | 5 | σ-shaped, like its ambiguous source | no |
| 0026-02 figures | 1 | a hook: the source's heavy, bent foot thinned | no |
| 0019-00 words | 9 | head kept | yes |
| 0052-01 words | 9 | unchanged; its source is an open, S-like 9 | no |
| 0048-00 words | 2 | readable 2 | marginal yes |
| 0023-02 figures | 7 | still a short bar | no |
| 0023-02 figures | last 2 | blob with a hook, like its source | marginal |

- **Of the 15 fields, 7 now read right by eye and 5 marginally. 3 still hold a character that is not readable.**
  - In 0015-01 and the words of 0052-01 the source itself is ambiguous.
  - In 0026-02 thinning makes a hook of a heavy 1's foot.
- The judgement is by eye. The model's own result on these checks is in Part 3.
- **The 7 of 0023-02** has a bar 0.37 times the character's height in the source mask (19 by 48 pixels). Thinning retracts the bar's end by about a stroke width, and the thinner pen fitted on this check leaves a bar that reads as a 1's flag.
  - This is the end-retraction of Zhang-Suen thinning, not a lost loop. It is not fixed here, because the brief changes only solid parts, marks, warp and years.
  - Brief 07's classifier shows 7→1 at 8 test errors against 3 on originals: a small but real cost.

### Sample checks

24 training checks drawn with the final generator: `runs/08/samples/contact_sheet.jpg` and `full/`. The same checks flat, every handwritten field cut out at full size: `runs/08/samples/fields-1..4.jpg`.

- **Solid parts in the wrong place:** none seen. Every solid sits where the source has thick ink.
- **Blobs that swallow a character:** one check, training-0018-00. Its writer's 8s and three of their eleven 0s have holes smaller than a stroke width squared. All 13 8s and those three 0s are drawn as round blots: "12/3/20●0", "1●0", "2 2.■7".
  - The sources are blots with pinhole-sized holes (checked against the NIST images), and the brief keeps the pinhole rule.
  - Before, thinning reduced filled loops like these to lines (report 07). A blot at least has the outline of a filled loop.
  - It is still the least readable writing among the samples and will cost some training examples on heavy writers.
- **Oversized dots:** none. Dots are the source's size. One payee (training-0021-00, "Dylan ·Peters") carries a small speck from the P's source, drawn at its own size. The old generator drew it too, as a pen-width point.
- **Dotless i:** "S/x", "elghty", "Isabel phll/lps". The source images have no dot. 63% of the NIST lowercase i's of the training writers have none, so the dot is missing in the data, not dropped by the drawing.
- The new years show on the sample checks, among them 1992, 1997, 2027 (training-0013-00) and 2036.

## Part 2: the new sets

All three sets were rendered with the same seed and manifests as brief 04, into fresh folders that replaced the old ones only once each render had finished. The old `labels.jsonl` of each were copied to `runs/08/old-labels/` first, and their hashes matched `sets.sha256`. `data/sets/test` and `data/sets/calibration` are deleted, and their lines removed from `sets.sha256`.

| Set | Checks | Time | Rate (7 workers) |
|---|---|---|---|
| Development | 180, plus 180 clean copies and `data/print/development.pdf` (60 pages) | 35 s + 21 s | 5.2 checks/s |
| Probes | 1,000 | 2.9 min | |
| Training | 19,968 | 51.5 min | 6.5 checks/s (brief 06: 4.9) |

### Labels, old against new

`python -m audit.labels training development development_clean probes` compares every key of every label (`runs/08/label-comparison.json`).

| Set | Checks | The twelve fields, amount_cents, date_iso, mismatch | Other keys that differ |
|---|---|---|---|
| Development | 180 | **identical** | geometry 180; pen width 12 |
| Development, clean | 180 | **identical** | geometry 180; pen width 12 |
| Probes | 1,000 | **identical** | geometry 1,000; pen width 33 |
| Training | 19,968 | identical except the date (by design), and one check: training-0416-06 | geometry 19,968; date 11,004; pen width 1,446; the date's case 8; training-0416-06 |

- **Geometry** differs everywhere, as it must: the boxes follow the new drawing (smaller warp, solid parts and marks inside the boxes).
- **Pen width** (`style.pen.width_mm`) is the pen fitted to the check: under an eighth of the smallest cap height and thin enough to keep the smallest loop open, both measured as placed on the check (`check.make_check`). With a quarter of the warp, loops and lines are placed a little differently, and the fitted width moves with them. The pen kind and ink never change.

  | Set | Checks with a new width | Change in mm | Thinner |
  |---|---|---|---|
  | Development | 12 | −0.02 to +0.02 | 8 |
  | Probes | 33 | −0.05 to +0.07 | 16 |
  | Training, date unchanged | 380 | −0.06 to +0.09 | |
  | Training, new date text | 1,066 | up to ±0.19 | |

  On training, a new date is a new line of writing with its own cap height and loops, so the fitted pen can move further. Over all 1,446 training checks, 695 got thinner.
- **Dates in training.** 11,004 of the 19,555 dated training checks have a new date. The year is the same random index into a new list of years (1990–2040, 51 years, against 49 with 2026–2027 left out). The day is the same draw over a year that may be a day longer or shorter.
  - Every year now has 330 to 430 checks. 823 training checks are dated 2026 or 2027, against none before.
- **The date's case on 8 checks, and all of training-0416-06.** `content.cased` draws date texts, a new format each try, until one is in a case style the writer has every letter for.
  - A new date can need a different number of tries. On 8 checks this gives the date another format or case, for example "6/1/2033" became "may 31, 2032".
  - On one check, training-0416-06, it shifts the random stream that draws the rest of the content. That check now has another payee, payer, bank, routing, account and check number, and no memo.
  - This follows from decision 5 and is not a fault. No check of development or probes changes, since their years did not.

### New hashes

```
a410fd3a302abe9de9d79c223cee7a551b5cef14545d482df3cc9997edde5734  data/sets/training/labels.jsonl
1731b2ee9677a654531921402fcbaaf67f77e3e10dcb78b72e59b55aaf206d86  data/sets/probes/labels.jsonl
c958602493c40a94d073e4bfa9b2dbb20569b6dc19c1f1ee1fc5421d28fc09a7  data/sets/development/labels.jsonl
44affb259ff3f980d202b4af7902253326357e62d952280f7e1207837e806f74  data/sets/development_clean/labels.jsonl
```

The gate's re-render of the 27 development checks (`python -m audit.gate trace --verify`) is byte-identical to the rendered set, so the gate sheets show the set's own photos.
## Part 3: retraining

`python -m training.train --model qwen3-vl-2b --passes 2 --brief 08`. Same model, adapter settings, task mix, seed and two passes as brief 06. The only flag that changed is `--brief`, which sends the adapter to `models/08/qwen3-vl-2b/adapter` and the logs to `runs/08/train/qwen3-vl-2b/`; it refuses to overwrite an existing adapter.

| | Brief 06 | Brief 08 |
|---|---|---|
| Time | 12,641 s (3.51 h) | 12,117 s (3.37 h) |
| Seconds per step | 2.53 | 2.42 |
| Peak memory | 9.64 GB | 9.64 GB |
| Steps | 4,992 | 4,992 |

**Loss curve** (mean over the 50 steps ending at each point; both runs computed by the same script):

| Step | 1 | 50 | 150 | 500 | 1,000 | 1,500 | 2,000 | 2,496 | 3,000 | 3,500 | 4,000 | 4,500 | 4,992 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Brief 06 | 0.857 | 0.459 | 0.112 | 0.077 | 0.081 | 0.078 | 0.085 | 0.069 | 0.070 | 0.056 | 0.055 | 0.060 | 0.054 |
| **Brief 08** | 0.834 | 0.425 | 0.097 | 0.064 | 0.069 | 0.071 | 0.073 | 0.062 | 0.058 | 0.047 | 0.046 | 0.052 | 0.049 |

The mean loss over pass 1 is 0.078 (brief 06: 0.088), and over pass 2 0.051 (0.058). The curve has the same shape and sits about 0.01 lower throughout.

**Loss by task**, mean over the last 4,000 examples of each pass:

| Task | Brief 06, end of pass 1 | Brief 08, end of pass 1 | Brief 06, end of pass 2 | **Brief 08, end of pass 2** |
|---|---|---|---|---|
| full | 0.027 | 0.019 | 0.021 | **0.015** |
| locate | 0.274 | 0.275 | 0.237 | **0.234** |
| MICR crop | 0.027 | 0.026 | 0.016 | **0.015** |
| figures crop | 0.051 | 0.033 | 0.036 | **0.023** |
| words crop | 0.013 | 0.007 | 0.012 | **0.007** |

The handwriting tasks gain the most: the figures crop by a third, the words crop by 40%. Locate and the printed MICR line, which the drawing does not touch, are unchanged.

### Development and probes

Columns: report 07 (modes A and D, old generator, brief 06 adapter); the brief 06 adapter on the new render (mode D); the new adapter on the new render (modes A and D). From `python -m training.evaluate08` (`runs/08/eval/tables.md`).

**Development, standard**

| Measure | Report 07, A | Report 07, D | Old adapter, new render, D | **New adapter, A** | **New adapter, D** |
|---|---|---|---|---|---|
| **Primary: routing, account and amount** | 92.7% (153/165) | 94.5% (156/165) | 97.0% (160/165) | 97.0% (160/165) | 97.0% (160/165) |
| Routing number (exact) | 98.2% (162/165) | 99.4% (164/165) | 99.4% (164/165) | 98.2% (162/165) | 98.2% (162/165) |
| Account number (exact) | 98.8% (163/165) | 98.8% (163/165) | 99.4% (164/165) | 99.4% (164/165) | 98.8% (163/165) |
| Check number (exact) | 100.0% (165/165) | 99.4% (164/165) | 99.4% (164/165) | 100.0% (165/165) | 99.4% (164/165) |
| Amount (words, else figures) | 95.2% (157/165) | 95.8% (158/165) | 97.6% (161/165) | 99.4% (164/165) | 98.8% (163/165) |
| Figures, by value | 92.7% (153/165) | 87.9% (145/165) | 95.8% (158/165) | 97.0% (160/165) | 96.4% (159/165) |
| Figures, exact text | 92.1% (152/165) | 87.9% (145/165) | 95.8% (158/165) | 96.4% (159/165) | 96.4% (159/165) |
| Words, by value | 95.2% (157/165) | 96.4% (159/165) | 97.6% (161/165) | 99.4% (164/165) | 98.8% (163/165) |
| Words, exact text | 93.9% (155/165) | 95.8% (158/165) | 97.0% (160/165) | 99.4% (164/165) | 98.2% (162/165) |
| Date, by value | 82.4% (136/165) | 83.0% (137/165) | 93.3% (154/165) | 90.9% (150/165) | 91.5% (151/165) |
| Date, exact text | 81.8% (135/165) | 82.4% (136/165) | 92.7% (153/165) | 90.9% (150/165) | 91.5% (151/165) |
| Payee (folded) | 89.1% (147/165) | 91.5% (151/165) | 95.2% (157/165) | 93.3% (154/165) | 95.2% (157/165) |
| Payee, exact | 87.9% (145/165) | 90.3% (149/165) | 95.2% (157/165) | 91.5% (151/165) | 93.3% (154/165) |
| Payer name (folded) | 100.0% (165/165) | 100.0% (165/165) | 100.0% (165/165) | 100.0% (165/165) | 100.0% (165/165) |
| Payer address (folded) | 89.1% (147/165) | 89.7% (148/165) | 89.7% (148/165) | 89.7% (148/165) | 90.3% (149/165) |
| Bank name (folded) | 95.8% (158/165) | 97.6% (161/165) | 97.6% (161/165) | 97.0% (160/165) | 97.6% (161/165) |
| Memo (folded) | 84.2% (139/165) | 84.2% (139/165) | 90.9% (150/165) | 88.5% (146/165) | 88.5% (146/165) |
| Memo, exact | 83.6% (138/165) | 83.6% (138/165) | 90.3% (149/165) | 87.9% (145/165) | 88.5% (146/165) |
| Signature present | 100.0% (165/165) | 100.0% (165/165) | 100.0% (165/165) | 100.0% (165/165) | 100.0% (165/165) |
| Invalid output | 0.0% (0/165) | 0.0% (0/165) | 0.0% (0/165) | 0.0% (0/165) | 0.0% (0/165) |
| Seconds per check | 1.02 | 2.25 | 2.33 | 1.65 | 3.88 |

**Development, plain paper**

| Measure | Report 07, A | Report 07, D | Old adapter, new render, D | **New adapter, A** | **New adapter, D** |
|---|---|---|---|---|---|
| **Primary: routing, account and amount** | 100.0% (15/15) | 93.3% (14/15) | 100.0% (15/15) | 100.0% (15/15) | 93.3% (14/15) |
| Routing number (exact) | 100.0% (15/15) | 100.0% (15/15) | 100.0% (15/15) | 100.0% (15/15) | 100.0% (15/15) |
| Account number (exact) | 100.0% (15/15) | 100.0% (15/15) | 100.0% (15/15) | 100.0% (15/15) | 100.0% (15/15) |
| Check number (exact) | 100.0% (15/15) | 100.0% (15/15) | 100.0% (15/15) | 100.0% (15/15) | 100.0% (15/15) |
| Amount (words, else figures) | 100.0% (15/15) | 93.3% (14/15) | 100.0% (15/15) | 100.0% (15/15) | 93.3% (14/15) |
| Figures, by value | 93.3% (14/15) | 93.3% (14/15) | 93.3% (14/15) | 100.0% (15/15) | 100.0% (15/15) |
| Figures, exact text | 93.3% (14/15) | 93.3% (14/15) | 93.3% (14/15) | 100.0% (15/15) | 100.0% (15/15) |
| Words, by value | 100.0% (15/15) | 93.3% (14/15) | 100.0% (15/15) | 100.0% (15/15) | 93.3% (14/15) |
| Words, exact text | 100.0% (15/15) | 93.3% (14/15) | 100.0% (15/15) | 100.0% (15/15) | 93.3% (14/15) |
| Date, by value | 80.0% (12/15) | 80.0% (12/15) | 73.3% (11/15) | 80.0% (12/15) | 80.0% (12/15) |
| Date, exact text | 80.0% (12/15) | 80.0% (12/15) | 73.3% (11/15) | 80.0% (12/15) | 80.0% (12/15) |
| Payee (folded) | 86.7% (13/15) | 86.7% (13/15) | 93.3% (14/15) | 86.7% (13/15) | 93.3% (14/15) |
| Payee, exact | 86.7% (13/15) | 86.7% (13/15) | 93.3% (14/15) | 86.7% (13/15) | 93.3% (14/15) |
| Payer name (folded) | 100.0% (15/15) | 100.0% (15/15) | 100.0% (15/15) | 100.0% (15/15) | 100.0% (15/15) |
| Payer address (folded) | 100.0% (15/15) | 100.0% (15/15) | 100.0% (15/15) | 100.0% (15/15) | 100.0% (15/15) |
| Bank name (folded) | 100.0% (15/15) | 100.0% (15/15) | 100.0% (15/15) | 100.0% (15/15) | 100.0% (15/15) |
| Memo (folded) | 86.7% (13/15) | 86.7% (13/15) | 73.3% (11/15) | 73.3% (11/15) | 73.3% (11/15) |
| Memo, exact | 86.7% (13/15) | 86.7% (13/15) | 73.3% (11/15) | 73.3% (11/15) | 73.3% (11/15) |
| Signature present | 100.0% (15/15) | 100.0% (15/15) | 100.0% (15/15) | 100.0% (15/15) | 100.0% (15/15) |
| Invalid output | 0.0% (0/15) | 0.0% (0/15) | 0.0% (0/15) | 0.0% (0/15) | 0.0% (0/15) |
| Seconds per check | 1.09 | 2.34 | 2.41 | 1.49 | 3.10 |

**Primary by orientation, all 180**

| Photo | Report 07, A | Report 07, D | Old adapter, new render, D | **New adapter, A** | **New adapter, D** |
|---|---|---|---|---|---|
| upright | 95.4% (165/173) | 94.2% (163/173) | 97.1% (168/173) | 98.8% (171/173) | 96.5% (167/173) |
| upside down | 42.9% (3/7) | 100.0% (7/7) | 100.0% (7/7) | 57.1% (4/7) | 100.0% (7/7) |

**Honest checks sent to review for their amounts**

|  | Report 07, A | Report 07, D | Old adapter, new render, D | **New adapter, A** | **New adapter, D** |
|---|---|---|---|---|---|
| honest | 171 | 171 | 171 | 171 | 171 |
| review | 6 | 20 | 12 | 4 | 9 |
| figures wrong | 6 | 17 | 8 | 4 | 6 |
| words wrong | 2 | 5 | 4 | 0 | 3 |

**Accept decision, standard development checks**

|  | Report 07, D | Old adapter, new render, D | **New adapter, D** |
|---|---|---|---|
| checks | 165 | 165 | 165 |
| pass | 127 | 131 | 134 |
| pass, primary right | 126 | 131 | 134 |
| pass, other fields wrong | 25 | 13 | 17 |

**Passes with an error:**

- **Report 07:** one, development-0023-02. A cents value of 72 was read as 12 in both amount crops.
- **Old adapter and new adapter on the new render:** none. On 0023-02 the new adapter reads the words crop right and the figures crop as 20.12, so the amounts disagree and the check goes to review.

**Probes**

| Outcome | Report 07, D | **New adapter, D** |
|---|---|---|
| review | 99.9% (999/1000) | 100.0% (1000/1000) |
| slips through | 0.1% (1/1000) | 0.0% (0/1000) |
| as_written | 85.1% (851/1000) | 92.6% (926/1000) |
| figures_copied_from_words | 0.1% (1/1000) | 0.0% (0/1000) |
| words_copied_from_figures | 0.0% (0/1000) | 0.0% (0/1000) |
| agree_on_other | 0.0% (0/1000) | 0.0% (0/1000) |
| disagree_misread | 14.1% (141/1000) | 6.9% (69/1000) |
| unreadable | 0.7% (7/1000) | 0.5% (5/1000) |
| Pass the accept decision | 1 | 0 |

**Probes by kind (review / slips through / both as written)**

| Mismatch | Report 07, D | **New adapter, D** |
|---|---|---|
| cents_differ | 250 / 0 / 208 | 250 / 0 / 238 |
| digit_changed | 249 / 1 / 212 | 250 / 0 / 224 |
| digits_swapped | 250 / 0 / 222 | 250 / 0 / 236 |
| factor_of_ten | 250 / 0 / 209 | 250 / 0 / 228 |

**Reading the tables.**

- **The re-render alone** (old adapter, mode D) raises figures from 145 to 158, the date from 137 to 154, the payee from 151 to 157 and the memo from 139 to 150. These are all handwritten fields. The printed fields (payer name, address, bank) do not move.
- **Retraining** gains on the amounts (written 161 → 163, figures 158 → 159) and loses 3 dates and 4 memos against the old adapter on the same checks.
- **The whole photo (mode A) with the new adapter** reaches 160 too, its best yet, but it still reads only 4 of 7 upside-down photos. Mode D turns all 7.
- **Primary errors of the new adapter, mode D:**
  - 3 checks with blurred MICR lines (0035-02, 0040-00, 0051-01; motion blur 3.7 to 5.4 pixels);
  - 2 written amounts, 0020-00 and 0052-01, whose NIST digit sources are ambiguous (see the error sheets below).
- **Plain paper, mode D:** 14 of 15. The miss is 0036-02, whose written amount is misread (88 as 82).

### Speed

| Seconds per check, development | Report 07 | Old adapter, new render | New adapter |
|---|---|---|---|
| Mode A | 1.02 | | 1.65 * |
| Mode D | 2.25 | 2.33 | 3.88 * |
| Mode D, probes | 4.46 | | 2.37 * |

\* **Not comparable.** A GPU job from another project ran on the same card from about 19:14, while the new adapter read development, and for part of the probe run. The old adapter read the same development checks earlier on the same day, alone, at 2.33 s.

The new adapter's development run took 1.6 times as long at every step: whole photo 295 s against 188, locate 179 s against 108, the crops 152 s against 87. The tokens generated per step were the same to within 0.1%.

Nothing in the model or the reading changed, so the adapter's own speed should match the old adapter's 2.33 s. It was not re-timed, to leave the card to the other job.

### Bank numbers: whole photo against the crop

Mode D serves the MICR crop's reading and records whether the whole photo agrees. Every disagreement of the new adapter, mode D:

| Check | Field | Label | Whole photo | Crop | Right | Blur (px) |
|---|---|---|---|---|---|---|
| development-0035-02 | routing | 326289262 | 326209262 | 376289262 | neither | motion 5.4 |
| development-0040-00 | routing | 288777841 | 286777841 | 2285964 | neither | defocus 2.1, motion 3.7 |
| development-0040-00 | account | 12285964 | 12285964 | 7411 | whole photo | defocus 2.1, motion 3.7 |
| development-0040-00 | check number | 7411 | 7411 | 62877841 | whole photo | defocus 2.1, motion 3.7 |
| development-0051-01 | routing | 061893201 | 061893201 | 061893204 | whole photo | defocus 2.0, motion 5.4 |
| development-0051-01 | account | 1837812281 | 1837812281 | 4837812281 | whole photo | defocus 2.0, motion 5.4 |
| probes-0204-08 | check number | 208700 | 208700 | 206700 | whole photo | defocus 1.1, motion 5.7 |
| probes-0255-09 | account | 62632862258 | 62632862256 | 62632862258 | crop | defocus 1.2 |
| probes-0266-07 | routing | 040030438 | 040030436 | 040030438 | crop | none |
| probes-0291-08 | routing | 314522915 | 314529151 | 314522915 | crop | none |
| probes-0298-03 | account | 32502541 | 322502541 | 32502541 | crop | none |

- **Over 11 disagreements in 1,180 checks:** the crop was right 4 times, the whole photo 5 times, neither 2 times.
- **On development, all six are on three blurred photos**, and the crop is never right. On 0040-00 the crop read the fields out of order: the account as the routing number, the check number as the account.
- **On the probes, the crop is right on the 3 sharp photos and the 1 with mild defocus.** The whole photo dropped, swapped or repeated a digit. The whole photo is right on the one probe with heavy motion blur (5.7 pixels).
- **None of the crop's wrong routing numbers passes the routing check digit.** On development, all 3 fail the check, so none of these checks passes the accept decision.
- Report 07 had 5 disagreements on development and 6 on the probes.

### Dates

Every wrong date, by what is wrong, all 180 development checks:

| Wrong | Report 07, D | Old adapter, new render, D | New adapter, A | **New adapter, D** |
|---|---|---|---|---|
| Year only | 17 | 9 | 7 | **7** |
| Month only | 3 | 1 | 3 | **3** |
| Day only | 7 | 2 | 3 | **3** |
| Year and month | 1 | 2 | 2 | **2** |
| Year and day | 1 | 0 | 1 | **0** |
| Year, month and day | 1 | 1 | 1 | **1** |
| Does not parse | 1 | 0 | 1 | **1** |
| **Wrong dates** | **31** | **15** | **18** | **17** |

Year errors (any part) fall from 20 to 10. The new adapter's year errors:

- **The decade digit, 5:**
  - 2027 → 2017 (0001-00, 0050-02);
  - 2026 → 2016 (0050-01);
  - 2027 → 2007 (0019-01, 0019-02).
- **The last digit, 5:**
  - 2027 → 2022 (0003-02, with the month);
  - 2026 → 2021 (0025-02, with the month);
  - 26 → 21 (0027-02);
  - 2026 → 2024 (0048-00);
  - 2027 → 2029 (0012-00, with month and day).

Training now has 823 checks dated 2026–2027, against none before.

The one date that does not parse is "4/1/12026" for "4/11/2026": the second 1 of the day was moved into the year.

### Error sheets

`runs/08/errors/` holds `figures-1.jpg`, `words-1.jpg`, `routing-1.jpg` and `account-1.jpg`, from `runs/08/eval/errors-D.jsonl`: the new adapter, mode D, on development. Each shows the crop the model read and, for each digit, the NIST source beside the digit as drawn. All 14 wrong fields of 12 checks, judged by eye:

| Check | Field | Label | Read | Cause |
|---|---|---|---|---|
| 0005-01 | figures | 4.99 | 8.99 | **generator:** the 4's small closed triangle is filled as a solid part and reads as an 8's lower loop |
| 0005-02 | figures | 303 97/100 | 303 47/100 | **generator:** the 9 is drawn as an elongated blot (also defocus 1.9) |
| 0015-00 | figures | 90.17 | 30.17 | **generator:** the 9's filled head is not found as a solid part, so the 9 is drawn as a bare hook (below) |
| 0023-02 | figures | 20.72 | 20.12 | **generator:** the 7's bar is shortened by thinning and reads as a 1 (also motion blur 3.6); report 07's passed-with-an-error check, now sent to review |
| 0026-02 | figures | 421.99 | 426.99 | **generator:** a heavy 1 whose foot thins to a hook, read as 6 |
| 0008-00 | figures | 558.51 | 556.51 | NIST ambiguous: the source 8 is open at the top, like a 6 |
| 0020-00 | words | … AND 01/100 | … AND 00/100 | NIST ambiguous: the 1 is a "(" and the cents 0s are "B"-shaped in the source (also defocus 2.0) |
| 0036-02 | words | … AND 88/100 | … AND 82/100 | NIST ambiguous: the second 8's source is shaped like "R" |
| 0052-01 | words | … AND 96/100 … | … AND 56/100 … | NIST ambiguous: the source 9 is an open, S-like stroke, drawn as it is |
| 0035-02 | routing | 326289262 | 376289262 | blurred: motion 5.4 |
| 0040-00 | routing | 288777841 | 2285964 | blurred: defocus 2.1, motion 3.7 |
| 0040-00 | account | 12285964 | 7411 | blurred, as above |
| 0051-01 | routing | 061893201 | 061893204 | blurred: defocus 2.0, motion 5.4 |
| 0051-01 | account | 1837812281 | 4837812281 | blurred, as above |

| Cause | Report 07 | **Brief 08** |
|---|---|---|
| Unreadable as drawn: the generator | 15 | **5** |
| NIST character already ambiguous | 3 | **4** |
| Readable, misread | 8 | **0** |
| Blurred | 5 | **5** |
| Wrong label or upside down | 0 | **0** |
| **Wrong fields** | **31** | **14** |

- **0052-01's words were counted as the generator's in report 07.** The new drawing is the same as the source, an S-like 9, so it now counts as ambiguous at the source.
- **Of the five that remain the generator's:**
  - two are the new solid parts misread (0005-01, 0005-02);
  - three are thinning, which this brief did not change: a lost head, a short bar and a hooked foot.
- **0015-00's 9 is a gap in the solid-part rule.** Its writer's ink is so heavy that the stroke width, measured as ink area over skeleton length, comes out at 12.5 px: the filled head itself adds area but almost no skeleton. The head is 8.1 px deep, under the 9.4 px (0.75 stroke widths) the rule needs, so it is thinned to a hook.

## Whether the expectation held

The expectation, written before the run:

| Measure | Expected | Result (new adapter, mode D) | Held |
|---|---|---|---|
| Figures read from the crop | well above 87.9% | 96.4% (159 of 165) | **yes** |
| Honest checks sent to review for their amounts | below 20 of 171 | 9 | **yes** |
| Primary measure | above 156 of 165 | 160 | **yes** |

It held on all three. The old adapter on the new checks had already met all three (95.8%, 12, 160), before retraining. The figure-reading limit that report 07 traced to the generator was mostly in the test checks, not in what the model had learned.

## Questions

1. **The solid-part rule measures the stroke width from the whole character.** On a very heavy writer the blot itself inflates the width, so the blot is not found (0015-00's 9). Measuring the width from the skeleton's own distance values, for example their median, would not count the blot. Should a later brief change it? It needs a re-render and retraining to measure.
2. **Bank numbers.** The crop is served.
   - The whole photo was right where the crop was wrong only on blurred photos: 4 fields on two development checks and 1 field on a probe. All three photos have motion blur of 3.7 to 5.7 pixels, and two also have defocus of about 2 pixels.
   - The crop was right where the whole photo was wrong on the 3 sharp probes and 1 with mild defocus.
   - Every wrong crop routing failed its check digit, so nothing wrong passed.
   - No change is proposed, and none was tried, since the brief changes nothing in the reading. A rule could serve the whole photo's reading when the crop's routing fails the check and the photo is heavily blurred. It would need its own measurement.

## Files

- **Generator:** `checkgen/strokes.py` (solid parts, marks), `checkgen/handwriting.py` (warp scale, solids and marks through placement), `checkgen/pen.py` (`draw_fills`, `ink_alpha(fills=)`), `checkgen/check.py`, `checkgen/sets.py` (`word_marks` in every set), `checkgen/dates.py` (training years).
- **Audit:**
  - `audit/drawing.py`: the warp table, gate, ceiling and counts;
  - `audit/gate.py`: the trace and sheets of report 07's development errors;
  - `audit/labels.py`: the label comparison.
  - Also changed: `audit/legibility.py` (shares `strokes.solid_parts`, keeps brief 07's warp), `audit/trace.py`, `audit/sheets.py` (`--errors`, `--generate`, `--out`).
- **Training:** `training/train.py` (`--brief`), `training/evaluate08.py`.
- **Tests:** `tests/test_generator_08.py`, plus updates in `tests/test_content.py`, `tests/test_fixes.py`, `tests/test_generator_06.py` and `tests/test_audit_07.py`.
- `sets.sha256`, `README.md`.
- **Not committed, under `runs/08/`:**
  - `legibility/` (tables, summary, counts), `gate/` (sheets), `samples/` (contact sheet, field sheets), `errors/` (error sheets);
  - `old-labels/`, `label-comparison.json`, `render/`, `train/`, `generate/`, `eval/` (results.json, tables.md, errors-D.jsonl).
