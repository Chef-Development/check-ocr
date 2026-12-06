# Report 03: check generator

## Result

- **Built:** `python -m checkgen.render --set training --count N --out <folder>` draws synthetic checks with real NIST hand print (and CVL cursive in memos), photographs them in code, and writes one JSON label per check. A check is a pure function of the set, the unit's position in its manifest, the check's index in the unit, and the sealed seed. The same inputs gave the same bytes, both in the tests and between a 7-worker run and a 1-worker run.
- **Sample:** 300 training checks (units 1 to 100, 3 checks each) are in `data/sets/sample/`. The review set is in `runs/samples/`: `contact_sheet.jpg` (24 checks), `full/` (12 full-size images, their labels, and a copy of each with every label box drawn on it), and `stats.json`.
- **Speed:** 3.8 checks per second with 7 worker processes; 1.4 per second on one process; 3.2 per second on one process without the camera step.
- **Tests:** `python -m unittest` ran 54 tests: **OK** (18 from brief 02 and 36 new). **Node is not installed on this machine, so `node/test/amounts.test.js` was written but not run.** I checked the fixture instead against a line-by-line Python port of `numericCents` and `writtenCents`, kept outside the repo. All 802 consistent pairs parsed to the stored cents, and all 198 mismatched pairs disagreed, with the words giving the true cents.
- **One decision for the project owner:** 27% of the sample's checks have mixed-case amount words, because many writers cannot write common number words in any single case. See the question at the end.

## What was built

Every module is under `checkgen/`.

| Module | Does |
| --- | --- |
| `render.py` | Command line. Renders units in manifest order, 3 checks per unit by default, in parallel. Writes `<set>-<unit>-<index>.jpg` and `.json`, plus `labels.jsonl`. `--clean` skips the camera and writes PNG. Only `--set training` is accepted: evaluation families are not built yet. |
| `check.py` | Makes one check. Each purpose (layout, content, writer style, pen, handwriting, ink, camera) has its own generator derived from the seed, so changing one choice does not shift the others. |
| `content.py` | Payee, payer, address, bank, memo, amounts and date, with the case policy applied to every hand-printed field. |
| `amounts.py` | Amount bands, figures and words in common forms, the four mismatch kinds, and the Node fixture (`--fixture`). |
| `dates.py` | Twelve date formats, all accepted by `isoDate`. Training years are 2016 to 2025; 2026 and 2027 are held back for evaluation. |
| `casing.py` | The three case styles and the borrowing fallback. |
| `wordlists.py` | Name lists, each split into training and evaluation parts by a stable hash. Also the list of well-known real banks used to reject coined bank names. |
| `micr.py` | Routing numbers, check digit, the E-13B position layout, and drawing with GnuMICR. |
| `templates.py` | Template families: 40 training families, every fourth a business check. |
| `form.py` | The printed form and where each handwritten field goes; plain paper. |
| `backgrounds.py` | Ten background patterns drawn in code: five in the training half, five in the evaluation half. |
| `strokes.py` | Reduces any sample to its strokes: Otsu binarisation, speck removal, Zhang-Suen thinning, skeleton to line segments. |
| `handwriting.py` | Composes lines from a writer's samples, and draws `$ . , / -` in code. |
| `pen.py` | One pen per check (ink colour, ballpoint, gel or felt, width, grain). Inks the strokes and multiplies the ink onto the form. |
| `signature.py` | Generated signature: a spline through letter-like shapes. |
| `camera.py` | The phone-photo simulation; every range is in the `CAMERA` table. |
| `hands.py` | Reads one unit's samples from the archives through the index, with a per-process cache. |
| `fonts.py` | The font table, its two halves, the pinned hashes, and `python -m checkgen.fonts fetch`. |
| `review.py` | Contact sheet, full-size copies with box overlays, and sample statistics. |
| `seeding.py` | Reads the sealed seed (it never creates or prints it) and derives the generators. |

How the main parts work:

- **Handwriting.** Each sample is thinned to a one-pixel skeleton and kept as line segments, so NIST characters, CVL words, CVL digit strings, the drawn marks and the signature are all inked by the same pen. The pen draws the segments at twice the resolution, takes everything within the pen's radius of a line (a distance transform), and averages back down. No source's ink colour, stroke width or paper survives.
- **Writer style.** Each unit's style is fixed by the seed and the unit's position: capital height of 36 to 56 px at 300 dpi, x-height ratio, slant, letter and word gaps. Every NIST character is scaled by its class: capitals and digits to cap height; ascenders to cap height (with `t` and `i` shorter); x-height letters to the x-height; `g j p q y` drop 0.38 of a cap height below the baseline. Baseline, size, slant and spacing jitter a little. CVL words are scaled so their body (the dense rows of ink) matches the writer's x-height, with the bottom of the body on the baseline.
- **Case policy.** For each field, the generator picks capitals, lower case or capitalised words, among the styles the writer's letters fully cover. Payees, NIST memos and dates with month names are redrawn until a style covers them. Amounts first try 12 phrasings of the same value, and only then borrow the other case for the missing letters and set `mixed_case`.
- **Memos.** About half the checks carry a memo. Half of those use CVL phrases built only from words in the CVL texts (such as "computer paper" or "plants and animals"), written in the paired CVL writer's own words when that writer has them all. 15% use one of the paired writer's CVL digit strings; the manifest lists that writer among its CVL Digit Strings writers, as the brief's decision requires. Otherwise the memo is NIST print from a memo list.
- **MICR line.** E-13B at 8 characters per inch. Position 1 ends 5/16 inch from the right edge, and characters sit 0.20 to 0.30 inch above the bottom edge, inside the 3/16 to 7/16 inch band. Positions 1 to 12 are blank. The on-us field (account number, on-us symbol, check number) starts at position 13. The transit field uses 33 to 43. Business checks put the check number in an auxiliary on-us field from position 45 and leave 44 blank. The check number at the top right is the same string as the one in the MICR line.
- **Camera.** The check lies on a surface drawn in code (wood, desk, granite, fabric or dark), with a drop shadow, perspective, a rotation of up to 7 degrees (3% upside down), a lighting gradient, a soft shadow (40%), glare (18%), blur, sensor noise and JPEG compression at quality 68 to 92. The long side is 1280 to 1920 px. The whole check always stays in frame.
- **Geometry.** All geometry goes through the same homography as the image. Corners and boxes are four points each, in the order top left, top right, bottom right, bottom left of the check itself, so an upside-down check's "top left" point is at the lower right of the image.

## The label

These keys are the twelve fields of `node/pipeline.js`, holding exactly the text drawn, or null when the field is absent: `routing_number` through `memo`, and `signature_present`. Then:

| Key | Holds |
| --- | --- |
| `amount_cents` | The true amount. When the two amounts differ it follows the words. |
| `date_iso` | The true date, or null when no date is written. |
| `mismatch` | Null, or `digit_changed`, `digits_swapped`, `factor_of_ten` or `cents_differ`. |
| `geometry` | `image_size`, `corners`, and `boxes` for all twelve fields plus `micr_line`. A box is null when its field is absent. |
| `style` | `family` (`training-NN` or `plain_paper`), `check_size`, `pen` (ink, kind, width in mm), `case` per hand-printed field, `memo_source`, `mixed_case`. |
| `camera` | Rotation, upside down, shadow, glare, JPEG quality; null in clean mode. |
| `unit` | Set, position in the manifest, and check index. No writer IDs. |

`payer_address` joins its two lines with a newline.

## The 300-check sample

| Amount band | Sample | Target (brief's share / 1.01) |
| --- | --- | --- |
| up to $50 | 38.0% | 34.7% |
| $50 to $100 | 14.0% | 16.8% |
| $100 to $500 | 27.0% | 29.7% |
| $500 to $1,000 | 6.7% | 7.9% |
| $1,000 to $2,500 | 7.0% | 5.9% |
| $2,500 to $5,000 | 3.7% | 2.0% |
| above $5,000 | 3.7% | 3.0% |

The brief's shares add up to 101%, so they are used as weights, each divided by 1.01. With 300 checks the sample is within normal sampling error of the targets. The unit test, over 20,000 draws, matches every band within 1.2 points.

- **Mismatches:** 48 of the 291 checks with both amounts (16.5%): 18 digit changed, 13 digits swapped, 10 factor of ten, 7 different cents. That is about 1.5 standard deviations below 20% for this sample size. Over 20,000 draws the unit test gives 20% within 1.2 points, with every kind at more than 15% of mismatches.
- **Case styles** (fields with letters):

  | Field | Capitals | Lower case | Capitalised words |
  | --- | --- | --- | --- |
  | Amount in words (291) | 160 | 71 | 60 |
  | Payee (294) | 161 | 60 | 73 |
  | Date with a month name (85) | 42 | 18 | 25 |
  | NIST memo (58) | 36 | 8 | 14 |
  | Figures with `xx/100` or `no/100` (16) | 4 | 4 | 8 |

  The weights are 45% capitals, 20% lower case and 35% capitalised words. Capitals come out ahead because lower case is often not covered.
- **`mixed_case`: 80 of 300 checks (26.7%)**, from 41 of the 100 units. All are amount words. The letters most often borrowed are capital E (45 times), H, T and D, then small n, i and t.
- **Other contents:**
  - Memos: 170 of 300. 87 in CVL words, 25 CVL digit strings, 58 NIST print.
  - Absent fields: 6 dates, 6 payees, 9 written amounts; 10 checks unsigned.
  - Check sizes: 227 personal and 73 business, from all 40 families.
  - Years: 2016 to 2025 only.
  - Upside down: 10.
  - Inks: 128 blue, 102 black, 49 blue-black, 21 other. Pens: 191 ballpoint, 68 gel, 41 felt.
- **No plain-paper checks.** Brief 02's split put plain-paper writers only in the holdout (20) and development (5) sets; training has none. The plain-paper path is built and tested, but none appears in this sample.

## Speed

Measured on this machine's 8 CPU cores, rendering the sample:

| Run | Checks per second |
| --- | --- |
| 7 workers, with camera (the 300 sample) | 3.83 |
| 1 worker, with camera (30 checks) | 1.44 |
| 1 worker, clean, no camera (30 checks) | 3.17 |

Loading the writers' index entries takes 0.5 s. Each worker spends about 3 s opening the large zip archives once. Seven workers give only 2.7 times one worker's rate. The camera step does many passes over full-size float images and is probably limited by memory bandwidth; I did not profile it further. At this rate the full training manifest (1,536 units x 3 = 4,608 checks) takes about 20 minutes.

## Fonts

All fonts are under `data/fonts/` (not committed). `datasets.md` lists each one with its source, license and SHA-256, and `python -m checkgen.fonts fetch` re-downloads them and refuses any file whose hash differs.

- **MICR: GnuMICR 0.30 by Eric Sandeen, GPL-2.**
  - The author's site, sandeen.net, did not answer from this machine.
  - I took the author's own release archive as the Internet Archive captured it from sandeen.net in 2007. Its contents are byte-identical to the v0.30 tag of the maintained GitHub copy (github.com/alerque/gnumicr).
  - The Type 1 file is used, because the README says the TTF was converted by a third party and is less accurate.
  - At 300 dpi it renders 0.117 inch tall at 8 characters per inch, as E-13B requires.
- **Form fonts:** 31 families, Regular and Bold. Each comes from its authors' own repository pinned to a commit, or for DejaVu from the project's 2.37 release archive.
  - All are under the SIL Open Font License 1.1, except DejaVu: the Bitstream Vera license, with DejaVu's changes in the public domain.
  - Training half (16): Source Sans 3, Source Serif 4, Source Code Pro, Fira Sans, Fira Mono, Red Hat Text, Display and Mono, Montserrat, Public Sans, EB Garamond, Merriweather, Libre Baskerville, Cinzel, Lora, Courier Prime.
  - Evaluation half (15): IBM Plex Sans, Serif and Mono, Overpass, Overpass Mono, DejaVu Sans, Serif and Sans Mono, Work Sans, Archivo, Barlow, Cormorant Garamond, Crimson Pro, Spectral, JetBrains Mono.
  - Superfamilies stay in one half.
- **Liberation was dropped:** its GitHub release has no downloadable files.

## Tests (`tests/`, synthetic glyphs only)

The tests draw their "handwriting" with Pillow's built-in font and use a fixed test seed. They never read the index, the archives or the real seed. They cover:

- **MICR:** the check digit, rejection of every single-digit error, both prefix ranges, every character position (blank 1 to 12, on-us 13 to 32, transit 33 to 43, auxiliary on-us from 45 with 44 blank), the 5/16-inch right margin, the 3/16 to 7/16-inch band, and an on-us field that is too long.
- **Labels equal the drawn text:** for every printed and handwritten field, the MICR check number equals the top-right one, and absent fields have no box.
- **Mismatches:** share and kinds, that each kind does what it says, and that the figures forms carry their cents.
- **Separation:** the years (training never draws 2026 or 2027), every name list's halves (disjoint, and training checks use only training-half names), and coined bank names never matching a real bank.
- **Determinism:** the same inputs give identical bytes and labels, in clean and camera modes. Another check index or another seed gives different bytes.
- **Geometry:** label boxes and corners stay inside the image. Nothing but the MICR line reaches into the bottom 5/8 inch, allowing for the pen's radius.
- **Case policy:** cases mix only when no single style covers the text, and when they mix, the form used is not coverable by any style. Payees are redrawn, never mixed.
- **Ink and strokes:** ink multiplies onto the form, so printed lines show through. A soft grey "scanned" glyph and a binary one reduce to the same strokes, and every source gets the same stroke width.
- **Layout:** plain paper, both check sizes, and the family numbers.

The form tests need the fetched fonts and skip without them.

## Choices made where the brief left room

- **New dependency: `opencv-python-headless` 5.1.0.95**, installed with `--no-deps`; numpy and torch are unchanged. It is used for the pen's distance transform (one stroke profile for every source), connected components, and the camera's perspective warp.
- **Name lists** are split by a hash of each entry, so adding an entry never moves another. Closed word classes (street types, business suffixes such as LLC, bank kinds such as "Savings Bank") are shared between halves, as they are not names.
- **Bank names** are coined from two parts (for example "Amber" + "ridge" gives "Amberridge Savings Bank"). A name is rejected if its distinctive part equals, or contains, a name from a list of 280 well-known US and international banks and credit unions. None of the 1,984 possible coinings matches.
- **Not in the label text:** the line some writers draw after the written amount, the printed `$`, and the printed word "DOLLARS". On plain paper the `$` is written by hand, so it is part of `amount_numeric`.
- **The MICR clear band** holds only the MICR characters and the background tint. The pattern continues there, as on real checks.
- **Evaluation families** are not built, and the renderer refuses any set but training. The family code already derives every family from the sealed seed and the half, so holdout families will never be written down.

## What still looks unlike a real check

- **Hand print only.** Every amount, payee and date is printed from single NIST characters, which were written in separate boxes. Real checks are often cursive, with joined letters and uneven spacing. Only memos are cursive.
- **Mixed-case amount words** on 27% of checks ("FOURTeeN HUNDReD"). People do not write like that.
- **Letter size and proportions are normalised** per class, so the writer's own proportions (a large capital, a small `o`) are lost, and the writing is more regular than real writing.
- **Strokes have no pressure:** uniform width, no ink blobs, no pen lifts or skips. Ballpoint grain is noise, not directional. A felt pen is only a blurred gel pen.
- **CVL memos** come from literary texts ("plants and animals", "the University"). Digit-string memos come from a fixed set of 26 strings.
- **Signatures** are generic scribbles, with no relation to the payer's name.
- **The writing stays inside its zone.** Real writers overrun boxes, write over printed labels, and cross things out.
- **Forms are clean and conventional:** only two sizes and conventional positions. There are no real-style logos, padlock icons, microprint, watermarks, void pantographs, stubs or perforations. Logos are simple shapes.
- **Paper is perfectly flat:** no folds, curl, creases, stains, stamps, endorsements or bank processing marks.
- **The MICR line** is printed crisply in a font, without toner texture.
- **Camera:**
  - Surfaces are simple procedural textures.
  - There are no fingers or other objects, no lens distortion, defocus or motion blur, and no white-balance casts.
  - The check is always fully in frame.
  - Perspective comes from random corner shifts, not a modelled camera pose.
- **No very small amounts** (under $1) and no amounts over about $50,000.

## Question for the project owner

**Should amount words with mixed case stay?** The brief's policy picks the case style a writer can cover, and borrows the other case only as a last resort. With the either-case writers, that last resort is common:

- 549 of the 1,536 training writers (36%) cannot write at least one number word in any single style. The most common are "eighty", "eighteen", "thirteen", "eight", "thirty" and "thousand". For example, a writer may have no capital E and no small g.
- As a result, 27% of the sample's checks have borrowed letters in the amount words.

Two alternatives I measured on the 80 mixed checks:

- A "sentence case" style (first letter capital, the rest small) would fix only 1 of them.
- Treating letters whose two cases look alike (c, o, s, u, v, w, x, z) as interchangeable would fix 16.

The options are:

1. Keep the policy as it is. The model sees odd-looking mixed case in about a quarter of training checks, and labels stay exact.
2. Write the amount words of those writers in the case-alike letters' other case only (fixes about a fifth), and accept mixing for the rest.
3. Allow the style to change from word to word within the amount, e.g. "EIGHTY three hundred". This is also unnatural, but no word is internally mixed.
4. Skip the written amount (labeled null) when no single style covers it. This would make a missing written amount common, not rare.

My recommendation is option 1 for now: the labels stay exact, and the share is reported in every set's statistics. I'd reconsider once cursive amount words are available (report 02, question 2).
