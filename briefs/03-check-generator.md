# Brief 03: check generator

Run this in one fresh session. Stop when the report is written; do not render any evaluation set and do not train anything.

## Goal

Build the generator that draws synthetic checks carrying real handwriting, with labels, and render a sample from training writers for visual review.

## Decisions already made (report 02's questions)

- Handwritten amounts, payees, and dates are composed from NIST hand-printed characters. CVL words are used for memo lines only, because its vocabulary has almost no check words.
- CVL Digit Strings are treated as written by the CVL writers with the same IDs. Use only strings whose ID is a CVL writer in the training manifest.
- NIST writers follow the `either-case` rule, so a writer may lack a letter in one case. The case policy below handles it.

## Rules

- Use the repo's `.venv`. Dependencies: numpy, pillow, and `opencv-python-headless` if needed. Nothing else without a stated reason in the report.
- This session reads the training manifest only. Do not open the holdout, test, development, or calibration manifests.
- `data/`, `models/`, and `runs/` stay uncommitted. Never commit a rendered check, a font file, a manifest, or a seed. Keep machine paths out of committed files.
- Fonts come from their authors' official sources with a clear license. Put them under `data/fonts/` and add each to `datasets.md` with its source, license, and SHA-256. For the MICR line use GnuMICR (GPL). If no clearly licensed E-13B font can be obtained, stop and report.
- Small modules, no dead code, comments only where the reason is not obvious.

## What a check is

A check is a pure function of the set name, the unit's position in its manifest, the check's index within the unit, and the seed in `data/seal/seed.txt`. The same inputs give the same image bytes and the same label.

Each check has one label, a JSON object with:

- The twelve fields of `node/pipeline.js` (`routing_number` through `signature_present`), holding exactly the text drawn on the check, or null when the field is absent.
- `amount_cents` and `date_iso`: the true values. When the two amounts differ, `amount_cents` follows the words.
- `mismatch`: null, or the kind of difference between the two amounts.
- Geometry in final image pixels: the check's four corners, and a box for every field and for the MICR line.
- Style: template family, check size, pen, the case style of each hand-printed field, and a `mixed_case` flag.
- The unit's position in its manifest. No writer IDs.

## Layout

- Personal checks are 6 by 2.75 inches and business checks 8.5 by 3.5 inches, drawn at 300 dpi.
- A template family is a seeded set of choices: where each field sits within its usual zone, fonts, label wording, line and border style, colours, and a background pattern drawn in code.
- Split the font pool and the background styles into a training half and an evaluation half that never mix. Build 40 training families. Evaluation families (5 development, 10 test, 12 holdout) come later from the evaluation half; holdout family parameters must derive from the secret seed and never appear in the repo.
- Plain-paper checks have no printed form: the payee, both amounts, date, and signature are written by hand on blank or ruled paper, with no MICR line.

## MICR line

- E-13B at 8 characters per inch. Positions count from the right. Position 1 ends 5/16 inch from the right edge, and characters sit between 3/16 and 7/16 inch above the bottom edge. The bottom 5/8 inch holds nothing else.
- Positions 1 to 12 are blank (the amount field). The on-us field (account number and check number, with on-us symbols) uses positions 13 to 32. The transit field uses 33 to 43: transit symbol, nine digits, transit symbol. Business checks add an auxiliary on-us field from position 45 holding the check number.
- Routing numbers have a first-two-digit prefix of 01 to 12 or 21 to 32 and a valid check digit: `(3(d1+d4+d7) + 7(d2+d5+d8) + (d3+d6+d9)) mod 10 = 0`.
- Bank names are invented and are checked against a list of well-known real banks.
- The check number printed at the top right matches the one in the MICR line.

## Content

- Amounts follow these bands: up to $50, 35%; $50 to $100, 17%; $100 to $500, 30%; $500 to $1,000, 8%; $1,000 to $2,500, 6%; $2,500 to $5,000, 2%; above $5,000, 3%.
- Figures and words appear in the forms people use: with and without thousands commas, cents as decimals or over 100, "no/100" and "xx/100", "only", hyphenated or spaced tens, "twelve hundred" style. Every consistent pair must parse to the same cents under the grammar in `node/rules.js`.
- 20% of training checks carry mismatched amounts: one digit changed, two digits swapped, a factor of ten, or different cents.
- Dates use several formats. Training never uses the years 2026 or 2027, which are kept for evaluation.
- Payees are about 60% businesses and 40% people, built from word lists. Split every name list into a training part and an evaluation part that never mix.
- About half the checks have a memo. A few percent of training checks are unsigned, and a few lack a date, payee, or written amount, labeled null.

Write 1,000 text-only samples (figures, words, cents, mismatch kind) from the training sampler to `node/test/fixtures/amounts.json`, and add `node/test/amounts.test.js`, which checks that `numericCents` and `writtenCents` in `node/rules.js` return the stored cents for every consistent pair and disagree for every mismatched pair. Run it if Node is installed; otherwise say so.

## Handwriting

- One NIST writer writes every hand-printed field of a check, with one pen (colour and width) per check.
- Every sample, from NIST or CVL, is reduced to its strokes and re-inked with the same pen model, so the source dataset cannot be told from the texture.
- Words are composed with a steady letter height per writer, sensible baselines for tall and descending letters, and small jitter in spacing, baseline, and slant. Each character is picked at random from that writer's samples.
- Case policy: for each field choose all capitals, lowercase, or capitalised words, whichever the writer's samples fully cover for that text. If none does, pick another text for payees and memos. For amounts, borrow the other case for the missing letters as a last resort and set `mixed_case`.
- Dollar signs, points, commas, slashes, and dashes are drawn in code with the same pen.
- Memo lines use the paired CVL writer's words when that writer has them, otherwise NIST print.
- The signature is a generated scribble in the same ink.
- Ink is blended onto the form by multiplication, so printed lines show through.

## Camera

After the check is drawn, simulate a phone photo: the check on a surface drawn in code, with perspective, small rotation (a few upside down), a lighting gradient, a soft shadow, occasional glare, mild blur, sensor noise, and JPEG compression. The long side is 1280 to 1920 pixels. Keep every range in one table in the code. Offer a clean mode with no camera step. Label geometry follows the warp.

## This session's output

1. The generator, runnable as `python -m checkgen.render --set training --count N --out <folder>`.
2. Unit tests under `tests/`, on synthetic glyphs, never real data. They cover the MICR positions and check digit, that labels equal the drawn text, the mismatch share and kinds, the year and name-list separation, that the same inputs give identical bytes, that label boxes stay inside the image, and that the case policy mixes cases only when no single style covers the text.
3. A sample of 300 training checks under `data/sets/sample/`, and for review under `runs/samples/`: one contact sheet of 24 checks and 12 full-size images with their labels.
4. `reports/03-check-generator.md`, written once at the end: what was built; the sample's amount bands, mismatch share, case styles, and `mixed_case` share; checks rendered per second; font sources and licenses; an honest list of what still looks unlike a real check; and questions for the project owner only if a decision is needed.

Commit the code, tests, the fixture, `datasets.md`, `requirements.txt`, and the report to `main`, push, and stop.
