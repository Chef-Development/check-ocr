# Brief 08: draw characters that can be read, render again, retrain

Run this in one fresh session. It is long: rendering and training take hours. Do not end the session while a job is running; wait for it and carry on. Stop when the report is pushed.

## Goal

Report 07 found that the generator makes digits five times as hard to read as the handwriting it starts from (1.40% error against 0.27%), mostly by closing loops, and that 15 of the 31 wrong fields on the development error sheets are characters it drew unreadable. Fix the drawing, prove the fix with the audit's own measure, render the sets again, retrain with nothing else changed, and measure.

Expectation, written before the run: figures read from the crop rise well above 87.9%, honest checks sent to review for their amounts fall below 20 of 171, and the primary measure rises above 156 of 165.

## Decisions already made

1. **Solid parts are drawn solid** (report 07's remedy 1), with the pinhole rule kept. Say how the pen fitting treats a solid part.
2. **No borrowed digits** (report 07's question). Samples that still lack a loop stay in use. Skipping them costs 30% of all 0, 6, 8 and 9 samples and puts two hands into one figure string for 12% of writers, for 0.09 points. Writers do fill their loops, and a solid blob reads as a loop.
3. **Separate marks keep their size.** The dot of an i or j is drawn as large as the writer made it, not one pen width across. Cursive words keep their marks (`with_marks`) in every set, not only in training.
4. **The warp is sized by measurement,** by the rule in Part 1.
5. **Training years** are 1990 through 2040 with no gap. Evaluation years stay 2026 and 2027.
6. **Nothing else changes.** Same model, same adapter settings, same task mix, same two passes as brief 06, and the reading is report 07's mode D. The difference in results must come from the drawing and the years alone.
7. **Which sets are rendered now:** training, development and probes. The test and calibration sets are not rendered in this brief. They are rendered once, when the generator is frozen. Their old renders were drawn by the old generator and were never scored: delete `data/sets/test` and `data/sets/calibration` and take their lines out of `sets.sha256`, so nobody scores on stale checks.

## Rules

- Same as brief 07: the repo's `.venv`, `HSA_ENABLE_DXG_DETECTION=1`, nothing committed from `data/`, `models/` or `runs/`.
- Read the training, development and probe sets and the training and development manifests. Do not read the test, calibration or holdout manifests. The renderer still refuses the holdout.
- The new renders replace the old ones in `data/sets/`. Before replacing a set, copy its `labels.jsonl` to `runs/08/old-labels/`. Delete nothing else.
- Same seed and same manifests: a re-rendered check is the same check, drawn better.

## Part 1: the generator

1. **Solid parts.** Move the remedy from `audit/legibility.py` into `checkgen/`, so the generator and the audit share one implementation. The solid parts are warped and placed with the strokes.
2. **Marks,** as decided above.
3. **Warp size.** With solid parts on, draw the audit's test characters at 1, ½, ¼ and 0 times today's `WARP` values, all of them scaled together. Train and test the classifier per size, for digits, capitals and lowercase, with four seeds. Use the largest size whose mean accuracy is within 0.10 points of size 0 on digits, and within 0.30 points on capitals and on lowercase. Report the table.
4. **Years,** as decided above.

Add tests for each.

**Gate, before any set is rendered.** Draw the audit's test characters through the generator's own functions, with the chosen warp:

- digits are read at least 99.2% of the time (today 98.60%, originals 99.73%);
- capitals and lowercase are read no worse than today (97.0% and 91.0%);
- render the 27 development checks of report 07's error sheets again, and make the same sheets with the old drawn character, the new one and the NIST source side by side. Look at them. For each of the 15 fields report 07 put down to the generator, say whether the character can now be read. Do the same for two characters report 07 did not count, both in the figures of development-0023-02: the 7, whose top bar is drawn much shorter than in the source, and the last 2, drawn as a hook;
- render 24 sample checks to `runs/08/samples/` with a contact sheet and look at it for new faults: solid parts out of place, blobs that swallow a character, oversized dots.

If the gate fails, write the report and stop without rendering.

**The ceiling, measured beside the gate.** Draw the same test characters from the cleaned ink itself, not thinned: the mask placed, slanted and warped exactly as the generator's version is, at the chosen warp. Train and test the classifier on it with the same four seeds, and report it beside the generator's numbers for digits, capitals and lowercase. This is what a generator that drew the writer's own ink would reach. It gates nothing and changes nothing in this brief. It decides whether that larger change is worth making later, so go on to Part 2 whatever it shows.

## Part 2: render

Render training (19,968), development (180, with the clean copies and `data/print/development.pdf`) and probes (1,000). Then compare each new `labels.jsonl` with the old one:

- development and probes: the twelve fields, `amount_cents`, `date_iso` and `mismatch` are identical for every check;
- training: the same, except the date.

If anything else differs, find out why before going on. Update `sets.sha256`.

## Part 3: measure, retrain, measure

1. **The old adapter on the new development set,** mode D. This separates "the checks became readable" from "the training became better".
2. **Train** as in brief 06 on the new training set.
3. **The new adapter,** modes A and D on all 180 development checks, mode D on all 1,000 probes.

Report 07's Part 1 tables again, with three columns where they apply: report 07 (old adapter, old render), old adapter on the new render, new adapter on the new render. That is the primary measure and every field, standard and plain-paper checks, by orientation, the probes, honest checks sent to review, the accept decision with every pass that has an error described, and speed.

Three additions:

- **Bank numbers.** Over development and probes together, every check where the whole-photo and crop readings of routing, account or check number differ: which one was right. This decides which reading is served.
- **Dates.** Every wrong date by what is wrong: year, month, day, or does not parse.
- **Error sheets,** as in brief 07, for the new adapter under `runs/08/errors/`, with the count by cause. The number that matters is how many errors are still "unreadable as drawn: the generator". That decides whether the generator can be frozen.

## Output

Write `reports/08-legible-drawing-and-retraining.md` once, when everything is finished:

- what changed in the generator, the warp table and the size chosen, the gate's numbers, and the ceiling beside them;
- for each of the 15 characters and the two from development-0023-02, before and after;
- the label comparison and the new set hashes;
- training time and the loss curve beside brief 06's;
- Part 3's tables and the three additions;
- whether the expectation in the goal held;
- questions for the project owner only if a decision is needed.

Commit the code, tests, `sets.sha256` and the report to `main`, push, and stop. Sample and error sheets stay under `runs/08/`.
