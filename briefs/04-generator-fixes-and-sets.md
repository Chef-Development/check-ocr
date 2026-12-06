# Brief 04: generator fixes, evaluation families, and the first sets

Run this in one fresh session. Stop when the report is written; do not train anything and do not render the holdout.

## Goal

Fix what the review of the 300-check sample found, then render the training, calibration, probe, test, and development sets.

## Rules

- Same rules as brief 03: the repo's `.venv`, nothing committed from `data/`, `models/`, or `runs/`, no manifest contents, seeds, or writer IDs in the repo or in printed output.
- This session reads the training, calibration, test, and development manifests. It never opens the holdout manifest and never builds or prints holdout families.
- Rendering is long. Run it in the background and keep working; do not sit in a wait loop.

## Part 1: fixes from the review

The review looked at the contact sheet and twelve full-size checks.

1. **Illegible thick ink.** Felt and wide gel pens on small writing fill in the letters, and cursive memos become blobs (sample units 28 and 70). Tie the pen to the writing: keep stroke width under about one eighth of the capital height, and make CVL words large enough that their loops stay open. Add a test that an inked glyph keeps the holes its strokes enclose.

2. **Capital shapes inside lowercase words.** Checks whose label says `capitalized` and `mixed_case: false` still show words like "HartFord TowINg" (sample unit 10). The likely cause is the Constitution box: its letters are classed by the reference text, so a writer who printed that passage in capitals supplies capital shapes under lowercase labels. Check this first and say what you find. Then make each writer's alphabet boxes the reference for a case, and use a Constitution-box letter only when its shape matches that writer's reference for the labeled case better than the other case. For letters whose two cases share a shape, compare size against the writer's capitals.

3. **No more mixed-case words.** When a writer lacks a letter in the style being written, borrow that one letter from a donor instead of switching case. Donors are the NIST writers who are in no set (they failed the eligibility rule). Assign each donor to one set by a function of the sealed seed and the donor's ID, computed at render time and never written down, so a donor's letters appear in one set only. Replace `mixed_case` in the label with `borrowed_letters`, the count for that check. Words must never mix cases.

4. **Repeated letters.** A writer has one sample of most letters, so every "e" in a line is the same shape. Add a small random warp to each drawn character so repeats differ.

5. **Plain-paper checks in training.** Training has none, because only evaluation writers were marked for it. Make one training check in ten a plain-paper check, from any training writer. The fixed sets keep their marked writers.

6. **Camera.** Add defocus blur and motion blur at modest strength, widen JPEG quality to 40 through 92, add plain neutral surfaces (white, grey, black, light wood) so they make up about half, and let the check fill up to 95% of the frame. The check still stays fully in frame.

7. **Evaluation-only formats.** Hold two date formats and one written-amount phrasing out of training. Use them on about 10% of evaluation checks and mark those checks `unseen_format` in the label. They must still parse under `node/rules.js`; extend the fixture and its test to cover them.

After the fixes, render the same 300-check sample again with a fresh contact sheet and twelve full-size checks under `runs/samples/`, and compare the sample statistics with report 03.

## Part 2: evaluation families and content

- Build families from the evaluation half of the fonts and backgrounds: 5 for development, 10 for test, 5 for calibration. Each set uses only its own families. Family parameters come from the sealed seed.
- Evaluation, calibration, and probe checks draw names from the evaluation half of every list, and dates from 2026 and 2027.
- 5% of development and test checks carry mismatched amounts.
- The renderer must refuse the holdout set until a later brief enables it.

## Part 3: render the sets

All sets use the camera step unless stated. Each goes under `data/sets/<name>/` with its `labels.jsonl`.

| Set | Units | Checks | Notes |
| --- | --- | --- | --- |
| `training` | all 1,536 | 13 per unit, 19,968 in all | 20% mismatched amounts; 10% plain paper |
| `calibration` | the first 200 calibration units | 25 per unit, 5,000 in all | 5% mismatched amounts |
| `probes` | the last 100 calibration units | 10 per unit, 1,000 in all | every check mismatched, the four kinds in equal shares |
| `test` | all 180 | 3 per unit, 540 in all | |
| `development` | all 60 | 3 per unit, 180 in all | rendered twice: with the camera step, and clean at 300 dpi for printing |

Then build the print file for development: `data/print/development.pdf`, US Letter, one unit per page, its three clean checks at true size with thin cut lines between them and the unit's position printed small in the top margin, outside the checks. Nothing is added to the face of a check.

For every set, record in the report the number of checks, the share of each amount band, the mismatch share, the plain-paper share, `borrowed_letters` per check, the families used, and the SHA-256 of `labels.jsonl`. Commit a file `sets.sha256` holding those label hashes and check counts, and nothing else about the sets.

## Tests

Add tests, on synthetic glyphs only, for each fix in Part 1, and for these: every set uses only its own families and the right half of the name lists; evaluation dates fall in 2026 or 2027 and training dates never do; a donor is assigned to exactly one set and the same seed gives the same assignment; the probe set is entirely mismatched; the renderer refuses the holdout.

## Output

Write `reports/04-generator-fixes-and-sets.md` once, when everything is finished:

- What each fix changed, with the before and after numbers from the 300-check sample, and what you found about the Constitution box.
- The table of sets with their statistics and hashes, and the rendering speed.
- What still looks unlike a real check, updated from report 03.
- Questions for the project owner only if a decision is needed.

Commit the code, tests, fixture, `sets.sha256`, and the report to `main`, push, and stop.
