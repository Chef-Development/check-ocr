# Report 04: generator fixes, evaluation families, and the first sets

## Result

- **Fixes:** all seven review fixes are in, with before and after numbers from the same 300-check sample below. In short:
  - Loops that stay open after inking went from 85% to 92%. In 60 checks, every enclosed region wider than one pen width stayed open.
  - Letters drawn with the other case's shape went from 4.0% to 0.9%.
  - No word mixes cases any more (81 checks in report 03, 0 now). Instead, 38% of the sample's checks (25% of the full training set) borrow at least one letter from a donor writer.
- **Constitution box:** the hypothesis was partly wrong. NIST labels most Constitution-box letters by what the writer wrote, not by the reference text. "HartFord TowINg" came from the writer's lowercase alphabet box, where they printed capitals. See [Fix 2](#2-capital-shapes-inside-lowercase-words).
- **Sets:** training, calibration, probes, test and development (with the camera and clean) are rendered under `data/sets/`, and the development print file is `data/print/development.pdf`. The statistics and label hashes are below. `sets.sha256` is committed.
- **Speed:** 26,868 checks in 103 minutes on 7 worker processes, 4.3 checks per second overall: 4.6 for training, 3.7 to 4.1 for the evaluation sets with the camera, and 5.8 for the clean development render. The 300 sample ran at 3.95 checks per second, against 3.83 in report 03.
- **Tests:** `python -m unittest` ran 88 tests: **OK** (54 from earlier briefs, 34 new).
  - **Node is still not installed, so the two Node tests were written but not run.** I checked both fixtures against a line-by-line Python port of `numericCents`, `writtenCents` and `isoDate`, kept outside the repo. All 1,200 amount samples and all 560 date samples passed.
  - I also parsed every label of the 300 sample and of all five sets with the same port. All 26,868 set labels and all 300 sample labels gave the stored cents and ISO date, and every mismatched pair disagreed.
- **One question for the project owner:** business checks on the Letter print sheet. See the end.

## Part 1: the fixes

The sample is the same as in report 03: training units 1 to 100, three checks each, the same seed. Report 03's code was run again from a scratch worktree, and both versions were instrumented the same way, so every "before" number below comes from the same 300 checks.

### 1. Pen tied to the writing

- **What changed:**
  - The pen width is now capped at one eighth of the writer's capital height. It is also capped by the smallest loop in the line: a loop must stay at least 1.6 pen widths across, with a floor of 0.25 mm.
  - A writer given a thick pen writes larger, up to 1.25 times.
  - CVL memo words are drawn up to 1.5 times larger when their loops would otherwise close.
  - Before thinning, a hole in the source glyph smaller than one stroke width is filled, because it is a gap in the ink, not a loop. The loops that remain are recorded with the strokes.

| | Report 03 | Now |
| --- | --- | --- |
| Loops open after inking (all pens) | 84.6% | 91.6% |
| Felt / gel / ballpoint | 71.6% / 86.0% / 87.1% | 80.6% / 92.8% / 94.1% |
| Felt pen width (min, median, max) | 0.60, 0.87, 1.00 mm | 0.25, 0.43, 0.63 mm |
| Gel pen width | 0.41, 0.57, 0.75 mm | 0.22, 0.41, 0.60 mm |
| Ballpoint width | 0.30, 0.42, 0.55 mm | 0.18, 0.34, 0.52 mm |

- **Loops still closing:**
  - I checked them on 60 clean checks (units 1 to 20). All 938 enclosed regions wider than one pen width stayed open.
  - The 273 that filled in were all narrower than one pen width (90% under 0.42), with a median area of 0.2 px at 300 dpi. They are slivers where two strokes nearly meet, not letter counters.
- **Fill:** the felt pen still fills more than the others, because its blur spreads ink past its nominal width.
- **New tests:**
  - A line of synthetic glyphs with loops ("8Bae0Dqg", 30 px capitals) inked with a 1 mm felt pen closes some loops; with the fitted pen, every loop the strokes enclose has paper inside.
  - The fitted width never exceeds an eighth of the capital height (500 random pens).
  - CVL words grow when their loops are too small for the pen.
  - Pinholes are filled before thinning, and loops are measured.

### 2. Capital shapes inside lowercase words

**What I found about the Constitution box.** The brief's hypothesis was that NIST labels Constitution-box letters by the reference text, so a writer who printed the passage in capitals would supply capital shapes under lowercase labels. That is only partly right. Across all 248,743 Constitution-box samples:

- **Eleven letters** (a b d e g h l n q r t) carry lowercase labels there, and all but g and q also carry capital labels. For these, the label follows what the writer actually wrote. The preamble has no capital E, yet there are 2,893 capital E's: from writers who printed in capitals and were labeled as such. These samples are mostly labeled correctly.
- **The other twelve letters of the preamble** (c f i j m o p s u v w y) have only a capital class in the Constitution box; k, x and z do not occur in it. Most of them are lowercase in fact. Their median height, measured against the writer's own capitals, is 0.62 for O, 0.61 for I and 0.66 for M. This is where the box mislabels case, but mostly for letters whose two cases look alike.
- **Unit 10's "HartFord TowINg"** did not come from the Constitution box at all. It came from the writer's lowercase alphabet box, where they printed capital N and F. NIST labels the alphabet boxes by their prompt, not by what was written.

**What changed.** A new module, `checkgen/shapes.py`, builds a reference from the donor writers' alphabet boxes: a nearest-neighbour model of each letter's two cases (shape, plus height against the writer's capitals). The first run caches it in `data/index/case_bank.npz`. Then, per writer:

- **Alphabet-box samples** are kept unless the reference is at least 70% sure they show the other case. Letters whose cases look alike once cropped (c k o p s u v w x y z) are kept as labeled, because either shape at the labeled height reads as that case.
- **Constitution-box samples of letters whose cases differ in shape** are kept only when they are nearer the writer's own vetted alphabet sample for the labeled case than to the other case's. When the writer has no alphabet sample of one case, the population reference decides on shape alone.
- **Constitution-box samples of letters whose cases differ mainly in size** (c i m o s u v w x z) are kept when their height agrees with the label. A capital must be closer to the writer's capital height than to their x-height, and a small letter the reverse.

Over the 100 sample writers, 99.4% of capital-box and 97.0% of lowercase-box letters were kept. Of the Constitution box, 85.8% of shape-distinct letters were kept, but only 23.6% of the folded capital class (most of it is lowercase). Writers lose 0.8 letter classes on average.

| | Report 03 | Now |
| --- | --- | --- |
| Drawn letters of shape-distinct classes (a b d e f g h j l n q r t) whose shape reads as the other case (reference at least 70% sure) | 291 of 7,256 (4.0%) | 63 of 7,146 (0.9%) |

**Tests:** synthetic capital and lowercase glyphs, with a population reference built from 24 synthetic writers, are used to check four things:

- a capital-shaped n in the lowercase box is dropped, and the other alphabet letters are kept;
- Constitution-box e's with capital shapes and a T with a small shape are dropped by comparison with the writer's own alphabet;
- of the O's, only capital-sized ones are kept;
- when the writer has no small a, the population decides on shape.

### 3. No mixed-case words

- **Words never mix cases:** each word is all capitals, all small, or one capital followed by small letters. Ordinals such as "5th" stay small.
- **When a writer's letters cannot cover a text in any style:**
  - The text is redrawn or rephrased first: payees and NIST memos are redrawn, and amounts try 12 phrasings.
  - If that fails, the style missing the fewest letters is used, and each missing letter is borrowed, in that case, from a **donor**: a NIST writer who is in no set because they fail the sealed either-case rule.
  - One donor holding every missing letter is preferred.
- **How donors are assigned to sets:**
  - Each donor lends to one set only. The set is a function of the sealed seed and the donor's ID (SHA-256, weighted half to training, a tenth to each other set, holdout included).
  - It is computed at render time and never written down.
  - 682 donors lend to training; 121, 137, 118 and 120 to calibration, probes, test and development.
- **Label:** `style.borrowed_letters` (the count of drawn letters from donors) replaces `mixed_case`.

| | Report 03 | Now |
| --- | --- | --- |
| Checks with a word that mixes cases | 81 (`mixed_case` on 80) | 0 |
| Checks with a borrowed letter | none borrowed | 113 (37.7%) |
| Borrowed letters per check (mean, max) | | 0.95, 9 |

- **Why the borrowed share is higher than report 03's 26.7%:** vetting removes letters from writers, and each removed letter must now be borrowed. In a simulation over the sample's 300 checks, the same policy without any vetting borrows on 26.7% of checks, and with full vetting on 40.7%. Trusting the alphabet boxes for the look-alike letters brought it to 37.7%, which is what the sample shows.
- **What it looks like:** a borrowed letter is drawn with the writer's slant, size, spacing and pen, so it differs from the writer's own letters only in its form.

### 4. A small warp per character

- **What changed:** every drawn character (NIST letters and digits, CVL words and digit strings) gets its own small warp about its centre: a rotation, a horizontal stretch and a shear, drawn from normal distributions with standard deviations of 2.5 degrees, 4% and 0.04, plus two smooth sine waves that move its strokes by about 2.5% of its size (standard deviation).
- **Reuse:** 49% of repeated letters within a field reuse an already-drawn sample (47% before). These now differ on the page.
- **Tests:** each drawing of a sample differs from the last, two copies of the same letter in one line never get the same strokes, the warp keeps a glyph's loops, and a sample without strokes passes through unchanged.

### 5. Plain paper in training

- **What changed:** one training check in ten is drawn on plain paper (a function of the seed and the check), whatever the writer's mark. The fixed sets keep their marked plain-paper writers: development has 5 such units, 15 of 180 checks.
- **Sample:** 35 of 300 checks (11.7%) are on plain paper, against none in report 03.

### 6. Camera

| | Report 03 | Now |
| --- | --- | --- |
| Defocus (disk blur, radius 0.8 to 2.2 px) | none | 29.0% |
| Motion blur (1.5 to 6 px) | none | 22.7% |
| JPEG quality (min, median, max) | 68, 81, 92 | 40, 68, 92 |
| Neutral surfaces (white, grey, black, light wood) | none | 50.7% (14.0, 14.3, 10.0, 12.3) |
| Check width / photo width (min, median, max) | 0.63, 0.81, 0.94 | 0.57, 0.78, 0.96 |

- **Fill:** the check's drawn width is now 60% to 95% of the photo's width; perspective adds up to about a point. Every check stays fully in frame, with a margin of 0.4% of the short side.
- **Report 03:** its fill already reached 94%, so this change mostly widened the range downwards.
- **Label:** the camera fields now record the surface, the fill, and the defocus and motion sizes.

### 7. Evaluation-only formats

- **Held out of training:**
  - Two date formats: "16th March 2026" (`dth month yyyy`) and "03.16.2026" (`mm.dd.yyyy`).
  - One written-amount phrasing: the fraction without "and", as in "Two Hundred Six 82/100".
- **Where they appear:** about 10% of evaluation, calibration and probe checks use one of them: the date on two in three, the amount words on one in three. The label's top-level `unseen_format` names the format, or is null.
- **Sample statistics:** in a 300-check training sample this is 0. Across the sets it is 9.7% in calibration (5,000 checks), 10.4% in the probes, 8.3% in test and 5.6% in development. The last two are below 10% by chance: they match the raw draws (45 of 540 and 10 of 180 checks drew under 0.1).
- **Node fixtures:**
  - `node/test/fixtures/amounts.json` grows from 1,000 to 1,200 samples. The first 1,000 are unchanged apart from a new `unseen_format` key, and the last 200 use the held-out phrasing.
  - `node/test/fixtures/dates.json` is new: 40 dates in each of the 14 formats, in all three case styles.
  - `node/test/dates.test.js` checks each against `isoDate`, with a fixed `today`.

### The sample, compared with report 03

| | Report 03 | Now |
| --- | --- | --- |
| Amount bands (up to $50, $50-100, $100-500, $500-1,000, $1,000-2,500, $2,500-5,000, above) | 38.0, 14.0, 27.0, 6.7, 7.0, 3.7, 3.7% | the same |
| Mismatches (of checks with both amounts) | 48 of 291, 16.5%: 18 digit changed, 13 swapped, 10 factor of ten, 7 cents | the same |
| Plain paper | 0 | 35 (11.7%) |
| Mixed-case words / checks with a borrowed letter | 81 / none | 0 / 113 (37.7%) |
| Amount words: capitals, lower, capitalised | 160, 71, 60 | 176, 53, 62 |
| Payee: capitals, lower, capitalised | 161, 60, 73 | 163, 50, 81 |
| Dates with a month name | 85 | 69 |
| Memos: CVL words, CVL digits, NIST | 87, 25, 58 (170) | 75, 23, 57 (155) |
| Absent date, payee, written amount; unsigned | 6, 6, 9; 10 | 6, 6, 9; 9 |
| Personal, business size | 227, 73 | 223, 77 |
| Inks; pens (ballpoint, gel, felt) | 128 blue, 102 black, 49 blue-black, 21 other; 191, 68, 41 | the same |
| Years | 2016 to 2025 | 2016 to 2025 |
| Upside down | 10 | 10 |

- **Unchanged draws:** amounts, mismatches, inks and pen kinds use their own generators, so they repeat exactly.
- **Changed draws:** the text fields changed because the case policy now redraws differently. The memo share moved by 15 checks, within sampling noise for 300 checks (one standard deviation is about 9).
- **Fewer lower-case amount words:** vetting leaves some writers with fewer small letters, so the lower-case style is covered less often.
- **Review files:** the new contact sheet and 12 full-size checks are in `runs/samples/`, and the report 03 sample is kept for comparison in `data/sets/sample_03/`.

## Part 2: evaluation families and content

- **Families:**
  - 5 development, 10 test and 5 calibration families. Each is built from the evaluation half of the fonts and backgrounds, and its parameters come from the sealed seed and its owner set.
  - Probes use the calibration families.
  - Asking for a holdout family raises an error, and so does asking the renderer for the holdout set; the renderer stops before it reads the seed or any manifest.
- **Content:** evaluation, calibration and probe checks draw every name from the evaluation half of the lists, and dates from 2026 and 2027. Training dates stay in 2016 to 2025.
- **Mismatches:**
  - 5% in calibration, development and test.
  - Probes are all mismatched. The kind is set by the check's ordinal in the set, so the four kinds are exactly equal.
- **Tests:**
  - every set uses only its own families and its own half of the name lists;
  - evaluation dates fall in 2026 or 2027 and training dates never do;
  - a donor lends to exactly one set, and the same seed gives the same assignment;
  - the probes are all mismatched, in equal kinds;
  - the renderer refuses the holdout.

## Part 3: the sets

Every set is under `data/sets/<name>/` with its `labels.jsonl`. "Mismatched" is the share of checks with both amounts whose figures disagree with the words.

| Set | Units | Checks | Mismatched | Plain paper | Borrowed letters: checks with any, mean, max | `unseen_format` | Families |
| --- | --- | --- | --- | --- | --- | --- | --- |
| training | 1,536 | 19,968 | 19.8% | 9.8% | 25.0%, 0.61, 25 | 0 | training-00 to 39, plain paper |
| calibration | first 200 | 5,000 | 4.8% | 0 | 23.9%, 0.58, 14 | 9.7% | calibration-00 to 04 |
| probes | last 100 | 1,000 | 100%, 250 of each kind | 0 | 23.0%, 0.58, 10 | 10.4% | calibration-00 to 04 |
| test | 180 | 540 | 4.6% | 0 | 22.8%, 0.59, 11 | 8.3% | test-00 to 09 |
| development | 60 | 180 | 4.5% | 8.3% | 28.9%, 0.79, 11 | 5.6% | development-00 to 04, plain paper |
| development, clean | 60 | 180 | the same checks without the camera, at 300 dpi | | | | |

Amount bands (share of checks):

| Set | up to $50 | $50-100 | $100-500 | $500-1,000 | $1,000-2,500 | $2,500-5,000 | above $5,000 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| target | 34.7 | 16.8 | 29.7 | 7.9 | 5.9 | 2.0 | 3.0 |
| training | 34.0 | 16.6 | 30.3 | 7.8 | 6.1 | 2.1 | 3.0 |
| calibration | 34.8 | 17.4 | 29.0 | 8.2 | 5.4 | 2.0 | 3.1 |
| probes | 34.5 | 16.6 | 29.0 | 8.7 | 6.7 | 1.9 | 2.6 |
| test | 32.2 | 14.4 | 31.1 | 9.1 | 7.2 | 2.0 | 3.9 |
| development | 33.3 | 18.3 | 27.2 | 8.3 | 9.4 | 1.1 | 2.2 |

SHA-256 of each `labels.jsonl` (also in `sets.sha256`, with the check counts):

| Set | SHA-256 |
| --- | --- |
| training | `8deeadf370ffa173dcf25667a4cfda3d2ee90761e31d273ce779057125bc4f91` |
| calibration | `1cd00fee1a37483116b75418addd0925dcfad948b1918587225a1f88761186da` |
| probes | `74175eda7a795427da8828b869a9807c79571e83e191d28cd33cd04339514354` |
| test | `d6eea42c40240b18be52d81f6d0798cfda1e4e00eef3cb97e6f2c7b5e8a978c0` |
| development | `00ed33f39a8c5c9d3dfa4f1012f230dab504f8e0b6049b66dba61844f55303b3` |
| development, clean | `c0f13ca40e7e9f3453b16ec0ee10d016571ee9385f5e43124221d696d3cd15b8` |

- **Dates:**
  - Training years are 2016 to 2025, each with 1,883 to 2,023 checks.
  - Every dated evaluation, calibration and probe check is in 2026 or 2027.
- **Plain paper:**
  - Development's 8.3% is its five marked plain-paper writers (15 checks).
  - Training's 9.8% is the one-in-ten draw.
- **The two development renders** have identical labels apart from the camera and geometry fields.
- **Borrowing in training:**
  - 708 of the 1,536 training units borrow at least once.
  - 1,990 checks borrow one letter, 45 borrow ten or more, and the most is 25: a writer with few usable letters writing a long amount.
  - The sample's 37.7% is higher than the full set's 25.0% because units 1 to 100 happen to include more writers short of letters.
- **Speed:**

  | Set | Time | Checks per second |
  | --- | --- | --- |
  | training | 73 min | 4.56 |
  | calibration | 22.5 min | 3.70 |
  | probes | 4.2 min | 3.97 |
  | test | 2.4 min | 3.82 |
  | development | 44 s | 4.08 |
  | development, clean | 31 s | 5.83 |

  - Loading the writers takes 1 to 2.4 s per set.
  - The first run also builds the case reference from the donors' alphabet boxes, which is then cached.
  - Sizes: training is 3.2 GB, all sets together 4.4 GB, and the print file 85 MB.
- **The print file:** `data/print/development.pdf` has 60 US Letter pages, one per development unit.
  - Each page holds the unit's three clean checks at true size (placed by their 300 dpi size), stacked and centred.
  - Each check has a thin grey cut line 1.5 pt outside it, and the unit's position is printed small in the top margin.
  - Nothing is drawn on a check.
  - I checked the file's structure (every cross-reference offset, stream length, page and image), and previewed a page's layout with PIL, because no PDF renderer is installed.

## What still looks unlike a real check

Still as in report 03:

- **Hand print only.** Amounts, payees and dates are printed from single NIST characters; only memos are cursive.
- **Letter proportions** are normalised per class, so the writing is more regular than real writing.
- **Strokes have no pressure,** and the felt pen is still a blurred gel pen.
- **Signatures** are generic scribbles.
- **Forms are clean and conventional,** paper is flat, and the MICR line is crisp.
- **Amounts:** none under $1 or over about $50,000.

New, or newly visible:

- **Borrowed letters are another person's letter forms.** A quarter of training checks contain at least one, drawn with the writer's slant, size and pen. A borrowed letter is usually not jarring, but a close look can find it.
- **Some letters still read as the other case.** Vetting drops a letter only when the reference is at least 70% sure, so ambiguous shapes stay: 0.9% of shape-distinct letters, for example an F drawn like a small f in "FOUR" (sample check `training-0046-02`).
- **Long amount lines are squeezed:** when the words fill the line, word gaps shrink until words almost touch ("TWOHUNDREDSIX" in `training-0010-01`). Real writers shrink their letters or wrap onto the next line.
- **Small slivers between strokes still fill in** with the felt pen. That is realistic, but the felt pen remains the least legible.
- **Camera:**
  - Surfaces are still procedural.
  - The blur is uniform across the frame (no depth of field across a tilted check).
  - There are no fingers, white-balance casts or lens distortion, and perspective is still random corner shifts.
- **Plain paper** is a clean, flat rectangle (blank or ruled), with no torn edges or folds, and the writing is laid out more evenly than a hurried note.

## Question for the project owner

**How should business checks be printed for development?**

- **The problem:**
  - A business check is 8.5 by 3.5 inches, exactly the width of a Letter page.
  - At true size its left and right edges fall in the strip most printers do not print (1/8 to 1/4 inch). That strip holds the border and the outer edge of the background. The printed text starts about 0.36 inch in and the MICR line 5/16 inch or more, so both survive.
  - 30 of the 60 pages carry at least one business check (24 one, 6 two). None has three, which would not fit at all.
- **The options:**
  1. Print as it is, accepting lost edges on 36 checks. Labels are unaffected; the photographed check just has a thinner border.
  2. Print business checks on Letter in landscape, two per page, so a unit can take two pages. This needs a change to "one unit per page".
  3. Re-render development with personal-size checks only. That changes the set, and development would then not match test's mix of sizes.
- **My recommendation:** option 1. Only the border is at risk, and the photographs then show a check with a thinner border. Take option 2 if the check's outline matters for the reader's crop. Tell me which, and I'll change `printsheet.py` in the next brief.
