# Brief 07: why digits are misread, and the reading fixes

Run this in one fresh session. Stop when the report is written. Do not retrain the model and do not change the generator in this brief.

## Goal

Full training did not move the primary measure (152 of 165 standard development checks before, 153 after). Report 06 points at the figures: read alone from a crop they are right only 86% of the time, and some drawn digits "cannot be read alone". Find out whether that limit is the model or the way the generator draws digits, and apply the reading fixes that need no retraining.

## Decisions already made (report 06's questions)

1. **Training years:** the next training set uses every year from 1990 through 2040, including 2026 and 2027. The hole taught the model that "202" is never followed by 6 or 7, which no real system would be trained to believe. Evaluation dates stay in 2026 and 2027. This takes effect at the next render, not in this brief.
2. **Which reading to serve:** the three-step reading, with the fixes in Part 1. One mismatched check in a thousand slipping through matters more than the extra reviews.
3. **Evaluation sets:** they will be rendered again once, together with the training set, after this audit's findings are fixed and before any test scoring. Nothing is re-rendered in this brief.

## Rules

- Same as brief 06: the repo's `.venv`, `HSA_ENABLE_DXG_DETECTION=1`, nothing committed from `data/`, `models/`, or `runs/`.
- Read the training, development, and probe sets and the training and development manifests. Not the test set, the calibration set, or their manifests.
- Use the adapter from brief 06 as it is.

## Part 1: reading fixes

1. **Upright first.** When the model's MICR box lies above its amount boxes, the photo is upside down. Turn the photo by 180 degrees and read it again from the start: whole photo, locate, crops. Say what you do for plain-paper checks, which have no MICR box.
2. **Keep the other amount out of each crop** at reading time, with the same shrink rule as in training, using the model's own boxes.
3. **Two readings of the bank numbers.** Keep both the whole-photo reading and the crop reading of the routing, account, and check numbers. The crop reading is the one served. Record whether the two agree.

Then measure on all 180 development checks and all 1,000 probes, beside report 06's modes A and B:

- the primary measure and every field;
- probes that slip through;
- honest checks sent to review for their amounts.

And one new table, the first look at the accept decision. A check **passes** when all of these hold: the routing number passes its check, the two readings of routing and account agree, the two amounts parse and agree, the date parses, the payee is present, and the signature is present. Plain-paper checks never pass. Report, for the 165 standard development checks: how many pass, how many of those have routing, account, and amount all correct, and what was wrong in each one that passed with an error. Report how many probes pass.

## Part 2: can the drawn digits be read?

The question is whether the generator's cleaning, re-inking, and warping destroy information that the original handwriting had.

1. **A legibility measure.** Train a small convolutional classifier on single digits, using training writers only, and test it on other training writers it never saw. Do this for each version of the same digits:
   - the original NIST image;
   - reduced to strokes and re-inked, with no warp;
   - re-inked with the warp;
   - re-inked with the warp, for each pen kind and for the thinnest and thickest widths the generator uses.

   For each version, train and test on that version, so the number measures what can be read from it and not a mismatch between versions. Report accuracy per version and the confusions that grow most. Do the same for capital letters and for lowercase letters.
2. **Where the loss happens.** For the step that loses the most, find the cause: loops that fill, strokes that merge or break, lost dots and bars, the hole-filling rule, the warp, the pen. Try the candidate remedies inside the audit code only and report how much of the loss each recovers.
3. **Error sheets.** For every development check where the fixed three-step reading gets the figures, the words, the routing number, or the account number wrong, make one row: the crop the model read, the label, and the output. For figures, add each digit's original NIST image beside the digit as drawn. Lay the rows out on sheets of about ten, as JPEGs under `runs/07/errors/`, large enough to judge the digits by eye. Group the sheets by field.
4. **Label noise.** From the error sheets and the classifier's confident mistakes on original images, estimate how often the NIST label itself is wrong or the original digit is unreadable.

## Output

Write `reports/07-digit-audit-and-reading-fixes.md` once, when everything is finished:

- Part 1's tables, and what each fix changed.
- The legibility table for digits, capitals, and lowercase, and the causes of the loss with the measured gain of each remedy.
- For the errors on the sheets, a count by cause: unreadable as drawn, readable but misread, wrong label, upside down, blurred, other.
- What should change in the generator, in order of measured gain, and what would remain.
- Questions for the project owner only if a decision is needed.

Commit the code, tests, and report to `main`, push, and stop. The error sheets stay under `runs/07/errors/`.
