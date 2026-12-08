# Brief 09: draw the writer's own ink, render again, retrain

Run this in one fresh session. It is long: rendering and training take hours. Do not end the session while a job is running; wait for it and carry on. Stop when the report is pushed.

## Goal

Report 08 cut the generator's digit error from 1.40% to 0.48%, and the primary measure rose to 160 of 165. Five of the 14 wrong fields left on development are still characters the generator drew unreadable: two solid parts that mislead, and three effects of thinning (a lost head, a shortened bar, a hooked foot). The same report measured the ceiling: the writer's own ink, placed and warped the same way, is read as well as the NIST originals (0.26% digit error), and capitals and lowercase gain 0.44 and 0.81 points.

So stop reducing samples to strokes. Draw each sample as its own ink, prove it reaches the ceiling, render again, retrain with nothing else changed, and measure. After this brief the generator is frozen if no error is caused by drawing.

Expectation, written before the run: no wrong field on the development error sheets is caused by the drawing (5 now), honest checks sent to review for their amounts fall below 9 of 171, the primary measure does not fall below 160 of 165, and no check passes the accept decision with routing, account or amount wrong.

## Decisions already made

1. **Every handwriting sample is drawn as its own ink:** the outlines of its cleaned mask, holes included, carried through the generator's placement (scale, width, slant, jitter, warp) and filled. This is how `audit/drawing.py` drew the ceiling and how marks are already drawn. It applies to NIST characters, CVL words and CVL digit strings.
2. **What goes.** Thinning, the pinhole rule, loop records, pen fitting, solid parts and mark parts are removed from the drawing of samples, with their tests. Delete what nothing uses any more. Report 08's question about the stroke width in the solid-part rule falls away with the rule.
3. **Stroke width is the writer's own,** scaled with the character. Measure it without thinning. Where a check's median stroke would be under 0.25 mm, grow that check's ink evenly up to 0.25 mm. Report the distribution of stroke width in mm over the training checks and how many were grown.
4. **The pen keeps its ink:** colour, density, grain and the felt blur, applied to the filled ink as now. Its width no longer changes a sample. Whatever the code itself draws from strokes (punctuation and other drawn marks, the signature) is drawn at the check's median stroke width, so it matches the handwriting. The label's pen width records that width.
5. **Cursive words keep every separate part that `with_marks` keeps.**
6. **A hand-printed lowercase i or j with no dot gets one.** Report 08 found that 63% of the NIST lowercase i's have no dot in the image, and on the sample checks they read as a slash or an l ("S/x Hundred", "phll/lps"). Draw the missing dot at the check's stroke width, above the stem, with a little jitter from a random stream of its own, so nothing else on a check changes. One writer in ten, chosen by a hash of the writer's ID, keeps dotless letters, so the model still meets them. Say whether the NIST images lost their dots in segmentation or the writers left them out, if the data can tell.
7. **The warp stays at a quarter.**
8. **Nothing else changes.** Same seed and manifests, same years, same model, adapter settings, task mix and two passes, and the reading is mode D.
9. **Sets rendered:** training, development and probes. Test and calibration stay unrendered until the freeze.

## Rules

- Same as brief 08: the repo's `.venv`, `HSA_ENABLE_DXG_DETECTION=1`, nothing committed from `data/`, `models/` or `runs/`.
- Read the training, development and probe sets and the training and development manifests. Do not read the test, calibration or holdout manifests. The renderer still refuses the holdout.
- The new renders replace the old ones in `data/sets/` once each has finished. Copy each old `labels.jsonl` to `runs/09/old-labels/` first. Delete nothing else under `data/`.
- Keep the brief 08 adapter. The new one goes to `models/09/`.
- The audit must still reproduce report 08's numbers for the brief 08 generator. If it needs the old drawing code for that, keep that code inside `audit/`, not in `checkgen/`.

## Part 1: the generator

Make the change, with tests: a filled loop stays filled, an open loop stays open, a dot keeps its size, a short bar keeps its length, a dotless i gets a dot and a dotted one gets no second dot, the pen's width does not change a sample, and no drawing path calls the thinning.

**Gate, before any set is rendered.** Draw the audit's test characters through the generator's own functions at warp ¼ with plain ink, four seeds:

- digits at least 99.65%, capitals at least 98.2%, lowercase at least 94.0% (report 08's ceiling: 99.74%, 98.38%, 94.23%);
- the same for each pen kind, reported, not gated;
- lowercase i read as l, with and without the added dots, beside report 08's 103 test errors;
- render the development checks of report 08's error sheets again and make the sheets with the NIST source, the brief 08 drawing and the new drawing side by side. Look at them. For each of the five fields report 08 put down to the generator (0005-01, 0005-02, 0015-00, 0023-02, 0026-02), say whether the character now matches its source;
- render 24 sample checks to `runs/09/samples/` with a contact sheet and the field sheets, and look at them for new faults: jagged or stepped edges, ink that looks pasted on, strokes too thin to survive the camera, a memo line whose weight clashes with the rest, drawn marks that do not match the handwriting.

If the gate fails, write the report and stop without rendering.

## Part 2: render

Render training (19,968), development (180, with the clean copies and `data/print/development.pdf`) and probes (1,000). Compare each new `labels.jsonl` with the old one: the twelve fields, `amount_cents`, `date_iso` and `mismatch` must be identical for every check of every set. If anything differs, find out why before going on. Update `sets.sha256`.

## Part 3: measure, retrain, measure

1. **The brief 08 adapter on the new development set,** mode D.
2. **Train** as in briefs 06 and 08 on the new training set.
3. **The new adapter,** modes A and D on all 180 development checks, mode D on all 1,000 probes.

Report 08's tables again, with the columns: report 08 (brief 08 adapter and render), the brief 08 adapter on the new render, the new adapter on the new render. That is the primary measure and every field, standard and plain-paper checks, by orientation, honest checks sent to review, the accept decision with every pass that has an error described, the probes, the bank-number disagreements over development and probes, the dates by what is wrong, and the error sheets under `runs/09/errors/` with the count by cause.

**Speed.** Time mode D on development with nothing else on the GPU. Check that before timing, and if another job is using the card, say so and give the time anyway, marked.

## Output

Write `reports/09-draw-the-ink.md` once, when everything is finished:

- what changed in the generator and what was deleted;
- the gate's numbers beside the ceiling, per pen kind, and the stroke-width distribution;
- for each of the five characters, before and after;
- what the sample sheets show;
- the label comparison and the new set hashes;
- training time and the loss curve beside brief 08's;
- Part 3's tables;
- whether the expectation in the goal held, and whether any wrong field is still caused by the drawing;
- questions for the project owner only if a decision is needed.

Commit the code, tests, `sets.sha256` and the report to `main`, push, and stop. Sample, gate and error sheets stay under `runs/09/`.
