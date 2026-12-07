# Report 06: generator updates, crop reading and full training

All numbers here come from the training, development and probe sets. **They are development results, not test results.** The test set and the calibration set were not read. One rule was broken: re-rendering the probes to check they had not changed made the renderer open the calibration manifest (see [Deviations](#deviations)).

## Result

- **Training:** Qwen3-VL-2B, two passes over the whole training set.

  | | |
  | --- | --- |
  | Checks | 19,968 |
  | Examples | 39,936 |
  | Optimizer steps | 4,992 |
  | Training time | 3.51 h |
  | Seconds per step | 2.53 (report 05: 3.40) |
  | Peak memory | 9.64 GB |
  | Loss, first step | 0.857 |
  | Loss, last 25 steps | 0.047 |

  No kernel fell back to a slower path.
- **Probes (1,000 mismatched checks):**

  | | A: whole photo | B: three steps |
  | --- | --- | --- |
  | Slip through (the two amounts agree) | 57 (5.7%) | 1 (0.1%) |
  | Sent to review | 943 | 999 |

  Reading each amount from its own crop stops the copying, as the brief intended. The one remaining slip is a misread, not a copy. This holds although a quarter of the words crops at reading time show part of the figures (see [Part 2](#part-2-crop-reading)).
- **Primary measure (routing, account and amount all correct), development, 180 checks:**

  | | Report 05 | A: whole photo | B: three steps, own boxes | C: three steps, label boxes |
  | --- | --- | --- | --- | --- |
  | Correct | 167 | 168 | 167 | 168 |

  The crops do not raise the primary measure. They help the written amount (157 → 159 of 165 standard checks) and hurt the figures (153 → 144).
- **The cost of mode B:** the figures crop misreads ambiguous handwritten digits that the whole-photo reading gets right.
  - Of the 171 development checks whose two amounts honestly agree, B sends 21 to review where A sends 6.
  - In 18 of the 21, the figures are wrong.
- **Boxes:** every predicted box overlaps the label's box by at least half, and every reading crop holds the whole field (165 MICR lines, 180 figures, 179 written amounts). The model also gives null for all 15 missing MICR lines and the one missing written amount. B and C differ by one primary check, so locating is not the weak step; reading is.
- **Dates:** right on 82.4% of standard checks, against 68.5% in report 05.
  - About half the remaining errors (17 of 32) are still the year alone, read as a training year: 2027 becomes 2021, 2026 becomes 2016.
  - The widened years leave a hole exactly where development dates sit. After "202", training years continue only with 0 to 5, 8 or 9, never 6 or 7.
  - A question about this is at the end.
- **Upside-down photos:** primary on 4 of 7 in B (3 of 7 in A).
  - The crop of an upside-down photo is itself upside down, and the MICR crop then reads 9 as 6.
  - The model's own boxes reveal the orientation. On all 165 development checks with a MICR line, the MICR box lies above the amounts exactly when the photo is upside down. That makes the fix cheap (see [What the errors suggest](#what-the-errors-suggest)).
- **"points":** the CVL images and labels are right. Our stroke cleaning dropped the dot of the i in 56% of the "points" samples and in about half of all CVL words with an i or j; that is fixed for training. Even so, the main reason is that "points" never appears in a training memo: development memo words seen inside training memos are read right 20 of 25 times, unseen ones 8 of 24.
- **Speed (batch 8, idle machine):**

  | Mode | Seconds per check |
  | --- | --- |
  | A: whole photo | 1.02 |
  | B: three steps | 2.11 |
  | C: three steps, label boxes | 1.52 |

  B is made of the whole photo (1.03), locate (0.59) and the three crops (0.48).
- **Output health:**
  - No invalid output in 2,360 full and locate readings.
  - The repetition stop never fired.
  - No reading reached its token limit. The longest full answer is 176 of 220 tokens.
- **Tests:** `python -m unittest` ran 176 tests: **OK** (138 from earlier briefs, 38 new). The Node tests were not run: `npm` is not installed here. `torch.__version__` is still `2.9.1+rocm7.2.1`; nothing was installed.

## Part 1: generator changes

Every change applies to the training set only. Each is a `Spec` field whose default keeps the old behaviour, or a draw made only when a training-only share is above zero. The development and probe sets therefore draw exactly the same random numbers as before.

**The evaluation sets did not change.**
- The development set re-rendered to a scratch folder gave the same `labels.jsonl` hash as `sets.sha256`, and all 180 images were byte-identical.
- The probes re-rendered the same way: same hash, all 1,000 images byte-identical.
- The committed generator fixtures (dates and amounts) regenerate byte-identical.

**The new training set** rendered in 68 minutes (4.88 checks per second, 7 workers). Its `labels.jsonl` hash is now `7972b13f…` in `sets.sha256`. Only that line was edited: the `sethashes` tool rewrites every set, which would have meant reading the test and calibration labels.

### Measured on the training sets

| | Old training set (brief 04) | New training set |
| --- | --- | --- |
| Years | 2016–2025 (10 years) | 1990–2025 and 2028–2040 (49 years); no 2026 or 2027 |
| Upside-down photos | 3.0% | 10.0% |
| Mismatched checks | 3,882 (19.4%) | 3,883 (19.4%) |
| … one digit changed | 26.9% of mismatches | 52.2% |
| … digits swapped, factor of ten, cents differ | 22.5%, 23.9%, 26.7% | 14.2%, 17.4%, 16.2% |
| Figures: decimal point | 71.8% | 49.8% |
| Figures: fraction over 100 after a space | 15.2% | 27.4% |
| Figures: "NO/100" | 2.3% | 6.3% |
| Figures: "XX/100" | 3.1% | 6.2% |
| Figures: trailing dash | 2.5% | 6.1% |
| Figures: whole dollars, nothing after | 5.1% | 4.1% |
| Payees from random syllables | 0% | 20% (checked by test, not marked in the labels) |

### What each change is

1. **Years** (`checkgen/dates.py`): training draws from 1990–2025 and 2028–2040. The committed date fixture keeps its old years, so it is unchanged.
2. **Upside down** (`checkgen/camera.py`): the share is now a `Spec` field, 10% for training. The draw is the same single draw as before.
3. **Mismatches** (`checkgen/amounts.py`): training weights the first kind tried {one digit 1/2, the other three 1/6 each}, with the others as fallbacks when a kind cannot apply. Other sets keep the old shuffle.
4. **Figure layouts** (`checkgen/amounts.py`): new training weights.
   - Whole dollars: point .30, bare .10, dash .14, fraction .18, XX .14, NO .14.
   - With cents: point .65, fraction .35.

   A test checks that every layout parses back to its cents with the scoring rules.
5. **Coined payees** (`checkgen/content.py`): one training payee in five is one to three words, each made of one to three syllables.
   - A syllable is an onset (single consonants, or clusters such as "br", "st", "th"), a vowel or vowel pair, and a coda 35% of the time.
   - Examples: "Cou Nufirt", "Haktu", "Nete Veenort".
   - The case is applied the same way as for real names.
6. **i dots and t bars** (`checkgen/strokes.py`, `with_marks`): see below.

### "points"

**What report 05 saw:** the memo `points` was misread on all five development checks that carry it, by both models.

**Findings:**
1. **The CVL images and labels are right.** There are 307 CVL images labelled "points"; every one in the sample I looked at reads as "points".
2. **Our code dropped the dot of the i.**
   - `strokes.clean` removes every connected part smaller than 2% of a word's ink, a rule written for single characters.
   - In a whole word the i dot is under 2%, so it went. The new rule (below) gives a dropped mark back in 173 of the 307 "points" images (56%), and in 314 of 600 sampled CVL words with an i or j (52%).
   - For comparison, it gives one back in 66 of 600 sampled words with no i, j or t (11%). Those are mostly detached parts of other letters, so the 52% somewhat overstates the dots alone.
   - Without its dot, "points" is easy to read as "parts" or "plants", two of the words the models wrote.
3. **But the main cause is that "points" is never in a training memo.**
   - CVL memos come from a fixed list of 42 phrases built from CVL words, split in halves. Training uses 24 phrases; the evaluation half has the other 18.
   - Development memo words that appear inside a training phrase ("plants", "computer", "paper") are read right 20 of 25 times.
   - Words never seen in training are read right 8 of 24 times: "points" 0 of 5, "full" 0 of 2, "surface" 1 of 4, "fortune" 3 of 6.
   - "full" and "surface" have no i at all, so the missing dot is not the whole story.

**The fix:** `with_marks` gives back a dropped part when it:
- is at least half a stroke width squared in area;
- lies over the word's letters;
- sits above the top quarter of the x-height band.

That restores i and j dots and detached t bars, and still drops commas after the word and specks below the line. Tests cover each case.

**Scope:** the fix applies to training only (`word_marks=True`), because the brief froze the development set. The development memo images still lack their dots. A question about this is at the end.

## Part 2: crop reading

**Boxes:**
- A box is the upright rectangle around the label's four-point box, in thousandths of the image.
- It is rounded outward (floor for the top-left corner, ceil for the bottom-right) so it always contains the field.
- A missing field is null.
- The model's boxes are checked (four integers, 0 to 1000, in order) before use. An unusable box counts as null.

**Crops** (`training/crops.py`):
- **Source:** cut from the original photo, not the downsized one.
- **Scale:** bicubic, to about 256 visual tokens (262,144 pixels, at most 4× upscaling). A crop's text is about three times larger than in the whole-photo view. Training and reading use the same rule.
- **Training margins:** drawn separately for each side. Left and right: 0.1 to 1.0 box heights. Top and bottom: 0.1 to 0.6. The draw is seeded by check, pass and task.
- **Keeping the other amount out:** if a figures or words crop would touch the other amount's four-point box (separating-axis test), all four margins shrink together in steps of ¾, ½, ¼ and 0 until it does not.
- **Reading margin:** fixed at the middle of each range (0.55 and 0.35 box heights).

**Words crops that cannot be cut:** on 2,147 training checks (10.8%), the photo is tilted so much that the upright box around the written amount already touches the figures, and no margin can keep them out. Those checks never draw the words-crop task and redraw among the tasks they can do.

**At reading time the other amount is not kept out.** The reading crop uses the fixed margin and no shrink rule, so it can take in part of the other amount:

| Words crops (mode B) that show part of the figures | Development | Probes |
| --- | --- | --- |
| Any part | 54 of 179 | 266 of 998 |
| More than half the figures | 23 | 124 |
| All of the figures | 5 | 25 |

Figures crops reach the words far less: 19 of 179 and 119 of 1,000 touch them, and none shows more than a tenth.

Training never showed the model a words crop with figures in it, yet no probe came back with the words copied from the figures. The model reads the line it was trained to read. Applying the same shrink rule at reading time, with the model's own box for the other amount, would match training and cost nothing; it is suggested below.

**Tasks per pass:** a seeded draw per check and pass, `full` 40% and 15% for each other task. A task the check cannot give is redrawn among those it can. Over the two passes, the 39,936 examples came out as:

| Task | Examples | Share |
| --- | --- | --- |
| full | 16,645 | 41.7% |
| locate | 6,210 | 15.6% |
| figures crop | 6,197 | 15.5% |
| MICR crop | 5,539 | 13.9% |
| words crop | 5,345 | 13.4% |

The MICR crop runs short because plain-paper checks have no MICR line. The words crop runs short because of the blocked checks above and checks with no written amount.

**Reading** (`training/generate.py`, `training/reading.py`):
1. The whole photo with the full prompt.
2. The whole photo with the locate prompt.
3. The three crops, each with its own prompt.

All at batch 8. The crop readings replace the MICR fields and the two amounts. The whole-photo reading stays, and the reason is recorded, when a box is null, a crop is too small to cut, or a crop reading is invalid or null. On development, the whole-photo reading was kept only for the 15 plain-paper checks with no MICR line and the one check with no written amount. On the probes, it was kept only for two checks where the model gave no box for a short written amount ("One", "Forty Five").

**Token limits:** full 220, locate 96, MICR 64, figures 48, words 96. Every training target fits: the longest full target is 185 tokens.

**Repetition stop:** a reading stops when it ends in a block of 1 to 16 tokens repeated at least four times over at least 24 tokens. It never fires on a training target, and it did not fire in any reading here.

## Training

Brief 05's settings, unchanged:
- LoRA rank 16, alpha 32, no dropout, on q, k, v and o of all 28 language layers (6,422,528 trainable parameters); vision tower frozen;
- AdamW at 2e-4, no weight decay, 3% linear warm-up (150 steps), then cosine to zero;
- gradient clipping at 1.0;
- batch 1 with 8 accumulated;
- bfloat16;
- seed 0;
- loss on answer tokens only.

The whole photo is still capped at 1,280 visual tokens (median 1,230).

| | |
| --- | --- |
| Time | 12,653 s (3.51 h) |
| Seconds per step | 2.53; the first step 35.9 s |
| Peak memory | 9.64 GB (allocator capped at 14.5 GB) |
| Longest sequence | 1,528 tokens |
| Pass 1 checkpoint | `models/06/qwen3-vl-2b/adapter-pass1` |

Steps are faster than report 05's 3.40 s: 43% of examples are crops of about 250 visual tokens instead of a whole photo of about 1,230, and locate answers are short.

**Loss curve** (mean over the 50 steps ending at each point):

| Step | 1 | 50 | 150 | 500 | 1,000 | 1,500 | 2,000 | 2,496 | 3,000 | 3,500 | 4,000 | 4,500 | 4,992 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Loss | 0.857 | 0.459 | 0.113 | 0.077 | 0.081 | 0.078 | 0.085 | 0.069 | 0.070 | 0.056 | 0.055 | 0.060 | 0.054 |
| Learning rate | 1.3e-6 | 6.7e-5 | 2.0e-4 | 2.0e-4 | 1.9e-4 | 1.6e-4 | 1.4e-4 | 1.1e-4 | 7.3e-5 | 4.3e-5 | 2.0e-5 | 5.1e-6 | 0 |

The mean loss over pass 1 is 0.088 and over pass 2 0.058. Over most of pass 1 the loss is flat at about 0.08, and it falls again as the learning rate drops in pass 2.

**Loss by task**, mean over the last 4,000 examples of each pass:

| Task | End of pass 1 | End of pass 2 |
| --- | --- | --- |
| full | 0.027 | 0.021 |
| locate | 0.274 | 0.237 |
| MICR crop | 0.025 | 0.016 |
| figures crop | 0.051 | 0.036 |
| words crop | 0.013 | 0.012 |

`locate` keeps the highest loss because a box one thousandth off still costs loss. The boxes are nonetheless all good enough (see [Box quality](#box-quality)). Of the crop tasks, the figures crop has the highest loss, which matches where mode B loses on development.

## Results on the development checks

Report 05's column is Qwen3-VL-2B, trained on a quarter of the training set for one pass, full prompt. "Seconds per check" is the whole reading for that mode, at batch 8, measured on an idle machine. The development generation was run twice and gave identical outputs; the second run's timings are used.

### Standard checks (165)

| Measure | Report 05 | A: whole photo | B: three steps, own boxes | C: three steps, label boxes |
|---|---|---|---|---|
| **Primary: routing, account and amount** | 92.1% (152) | 92.7% (153) | 92.7% (153) | 93.3% (154) |
| Routing number (exact) | 97.6% (161) | 98.2% (162) | 98.2% (162) | 98.2% (162) |
| Account number (exact) | 96.4% (159) | 98.8% (163) | 97.0% (160) | 97.0% (160) |
| Check number (exact) | 98.2% (162) | 100.0% (165) | 97.6% (161) | 97.6% (161) |
| Amount (words, else figures) | 94.5% (156) | 95.2% (157) | 95.8% (158) | 96.4% (159) |
| Figures, by value | 89.1% (147) | 92.7% (153) | 87.3% (144) | 86.1% (142) |
| Figures, exact text | 87.9% (145) | 92.1% (152) | 87.3% (144) | 86.1% (142) |
| Words, by value | 94.5% (156) | 95.2% (157) | 96.4% (159) | 97.0% (160) |
| Words, exact text | 91.5% (151) | 93.9% (155) | 95.8% (158) | 96.4% (159) |
| Date, by value | 68.5% (113) | 82.4% (136) | 82.4% (136) | 82.4% (136) |
| Date, exact text | 67.9% (112) | 81.8% (135) | 81.8% (135) | 81.8% (135) |
| Payee (folded) | 87.3% (144) | 89.1% (147) | 89.1% (147) | 89.1% (147) |
| Payee, exact | 84.8% (140) | 87.9% (145) | 87.9% (145) | 87.9% (145) |
| Payer name (folded) | 100.0% (165) | 100.0% (165) | 100.0% (165) | 100.0% (165) |
| Payer address (folded) | 89.1% (147) | 89.1% (147) | 89.1% (147) | 89.1% (147) |
| Bank name (folded) | 93.9% (155) | 95.8% (158) | 95.8% (158) | 95.8% (158) |
| Memo (folded) | 86.1% (142) | 84.2% (139) | 84.2% (139) | 84.2% (139) |
| Memo, exact | 83.0% (137) | 83.6% (138) | 83.6% (138) | 83.6% (138) |
| Signature present | 100.0% (165) | 100.0% (165) | 100.0% (165) | 100.0% (165) |
| Invalid output | 0 | 0 | 0 | 0 |
| Seconds per check | 1.12 | 1.02 | 2.11 | 1.52 |
| Full reading stopped for repeating itself | n/a | 0 | 0 | 0 |
| Full reading cut off at the token limit | 0 | 0 | 0 | 0 |

### Plain-paper checks (15)

| Measure | Report 05 | A: whole photo | B: three steps, own boxes | C: three steps, label boxes |
|---|---|---|---|---|
| **Primary: routing, account and amount** | 15 | 15 | 14 | 14 |
| Routing number (exact) | 15 | 15 | 15 | 15 |
| Account number (exact) | 15 | 15 | 15 | 15 |
| Check number (exact) | 15 | 15 | 15 | 15 |
| Amount (words, else figures) | 15 | 15 | 14 | 14 |
| Figures, by value | 14 | 14 | 14 | 15 |
| Figures, exact text | 14 | 14 | 14 | 15 |
| Words, by value | 15 | 15 | 14 | 14 |
| Words, exact text | 15 | 15 | 13 | 13 |
| Date, by value | 5 | 12 | 12 | 12 |
| Date, exact text | 5 | 12 | 12 | 12 |
| Payee (folded) | 11 | 13 | 13 | 13 |
| Payee, exact | 11 | 13 | 13 | 13 |
| Payer name (folded) | 15 | 15 | 15 | 15 |
| Payer address (folded) | 15 | 15 | 15 | 15 |
| Bank name (folded) | 15 | 15 | 15 | 15 |
| Memo (folded) | 11 | 13 | 13 | 13 |
| Memo, exact | 11 | 13 | 13 | 13 |
| Signature present | 15 | 15 | 15 | 15 |
| Invalid output | 0 | 0 | 0 | 0 |
| Seconds per check | 1.19 | 1.09 | 2.00 | 1.35 |
| Full reading stopped for repeating itself | n/a | 0 | 0 | 0 |
| Full reading cut off at the token limit | 0 | 0 | 0 | 0 |

The plain-paper checks have no MICR line, so B and C keep the whole-photo MICR fields there. The one B and C failure is a written amount whose crop reading gives "43/100" for "42/100".

**What the comparison shows:**
- **More data (A against report 05):** about the same primary measure (168 against 167 of 180). Better figures (+6), dates (+23 standard, +7 plain paper) and payees (+3, +2). Memo is no better (see "points").
- **Crops (B against A):**
  - The written amount gains 2.
  - The figures lose 9, and the account and check numbers lose 3 and 4, mostly on upside-down photos (see the errors below).
  - The other fields come from the whole-photo reading, so they are the same.
- **Locating (B against C):** within 2 checks on every field. The model's boxes are as good as the label's for reading.

### Primary measure by orientation, all 180

| Photo | A | B | C |
|---|---|---|---|
| Upright (173) | 165 | 163 | 165 |
| Upside down (7) | 3 | 4 | 3 |

Upside-down photos are 10% of the new training set (3% before). On development the whole-photo reading is still 3 of 7, as in report 05.

### Date errors by kind, development (180)

| Kind | Report 05 | A, B and C |
| --- | --- | --- |
| Year only, read as a training year | 37 | 17 |
| Year only, another year | 2 | 0 |
| Day or month only | 15 | 9 |
| Year and day or month | 5 | 5 |
| Not a date | 3 | 1 |
| **Total** | **62** | **32** |

The date always comes from the whole-photo reading, so it is the same in all three modes.

What the year errors look like:

| Written | Read as (times) |
| --- | --- |
| 2027 (four digits, 10 errors) | 2021 (4), 2022 (2), 2007, 2017, 2029, 2037 |
| 2026 (four digits, 4 errors) | 2016 (2), 2006, 2034 |
| 26 (two digits, 3 errors) | 16, 20, 21 |

The digits 6 and 7 after "202", and "26" and "27" as two-digit years, never occur in training. Every other ending does: 2016, 2021, 2036, 2037, 1996 and 1997 each appear about 400 times.

## Probes

All 1,000 probes (units 201 to 300), 250 of each kind of mismatch. **Review** means the two amounts disagree or one does not parse; **slips through** means they agree.

| Outcome | A: whole photo | B: three steps |
|---|---|---|
| **Sent to review** | 943 (94.3%) | 999 (99.9%) |
| **Slips through** | 57 (5.7%) | 1 (0.1%) |
| Both as written | 805 | 834 |
| Figures copied from the words | 36 | 1 |
| Words copied from the figures | 16 | 0 |
| Agree on a third value | 5 | 0 |
| Disagree, but not as written | 132 | 156 |
| One amount does not parse | 6 | 9 |

**By kind of mismatch** (review / slips through / both as written, out of 250 each):

| Mismatch | A | B |
|---|---|---|
| One digit changed | 224 / 26 / 203 | 249 / 1 / 206 |
| Two digits swapped | 236 / 14 / 205 | 250 / 0 / 217 |
| Factor of ten | 244 / 6 / 200 | 250 / 0 / 203 |
| Cents differ | 239 / 11 / 197 | 250 / 0 / 208 |

**Beside report 05** (the first 200 probes only, Qwen3-VL-2B):

| Outcome | Report 05, full prompt | A | B |
| --- | --- | --- | --- |
| Both as written | 160 | 163 | 180 |
| Copied, either way | 13 | 15 | 0 |
| Agree on a third value | 3 | 2 | 0 |
| Disagree, but not as written | 17 | 17 | 18 |
| One amount does not parse | 7 | 3 | 2 |

What the probes show:
- **The whole-photo reading still copies** at about the same rate as report 05 (52 of 1,000), even with twice the one-digit mismatches in training. More mismatched examples do not teach it to stop.
- **The crops nearly end it.** The one B slip, `probes-0277-00`, has figures "75.73" and words "seventy and 73 cents". The figures crop read "70.73", a 5 misread as 0 that happens to equal the words. The crop never sees the words, so this is a misread, not a copy.
- **More misreads in B** (156 against 132 "disagree, but not as written"). They are harmless here, because they still go to review. On honest checks the same misreads are the cost below.

## Box quality

On the 180 development checks, with the model's own boxes:

| Box | Overlap with label box at least half | Reading crop holds the whole field | Null although present | Null when absent |
|---|---|---|---|---|
| MICR line | 165 of 165 | 165 of 165 | 0 | 15 of 15 |
| Figures | 180 of 180 | 180 of 180 | 0 | n/a |
| Written amount | 179 of 179 | 179 of 179 | 0 | 1 of 1 |

On the 1,000 probes, every probe has all three fields:

| Box | Overlap at least half | Reading crop holds the whole field | Null although present |
| --- | --- | --- | --- |
| MICR line | 1,000 | 1,000 | 0 |
| Figures | 1,000 | 999 | 0 |
| Written amount | 998 | 998 | 2 ("One", "Forty Five") |

No locate output was invalid in either set. On development, the box itself, before the reading margin, holds the whole field for 164 MICR lines, 131 figure boxes and 143 written amounts. The reading margin is what makes up the difference, so it should not be cut.

## The cost on honest checks

179 development checks have both amounts. In 171 they honestly agree; the other 8 are mismatched on purpose.

| | A | B | C |
| --- | --- | --- | --- |
| Honest checks passed | 165 | 150 | 147 |
| Honest checks sent to review | 6 | 21 | 24 |
| Mismatched checks sent to review | 8 of 8 | 8 of 8 | 8 of 8 |

In B, 18 of the 21 honest reviews have the figures wrong and 5 have the words wrong (both in 2).

On the figures crop, the model reads only what is drawn, and the generator's hand-drawn digits are often ambiguous: a 9 drawn like a 1, a 6 like "£", an 8 like a 5 (examples below). The whole-photo reading gets most of these right. On an honest check there is no way to tell reading from copying, but the probes show the whole-photo reading copies 5.2% of the time. Some of its right answers here are likely the words read twice.

## Twenty errors in mode B

From `runs/06/eval/errors-B.jsonl`, grouped by cause. A and C are given when they differ.

### A. Figures read without the words (6)

| Check | Figures | Crop read | A read | Written amount |
| --- | --- | --- | --- | --- |
| 1. development-0027-00 | `90.00` | `10.00` | `90.00` | ninety and 00/100 |
| 2. development-0029-02 | `67.00` | `17.00` | `67.00` | sixty seven only |
| 3. development-0035-02 | `6 00/100` | `1 00/100` | `6 00/100` | Six And 00/100 |
| 4. development-0027-01 | `981.50` | `181.50` | `981.50` | nine hundred eighty one and 50/100 |
| 5. development-0034-02 | `80.18` | `51.05` | `80.18` | EIGHTY AND EIGHTEEN CENTS |
| 6. development-0011-00 | `2.69` | `269` | `2.69` | none, so the primary fails |

Looked at as crops, the first five digits are drawn so that the crop's reading is a fair one: the 9s are open hooks like a 1, the 6 is a looped "£" shape. In check 6, the decimal point sits low, on the line, and the crop dropped it. The label boxes (C) give the same readings, so the box is not the cause.

**Suggestion:** look at how the generator draws 9, 6 and 8 for these hands, and give the figures crop more training. Its loss is the highest of the crops.

### B. Upside-down crops: 9 read as 6 (3)

| Check | Field | Label | Crop read | A read |
| --- | --- | --- | --- | --- |
| 7. development-0040-01 | routing | `051322863` | `061362283` | right |
| | account | `193092354458` | `193062354458` | right |
| 8. development-0009-02 | routing | `212910687` | `212610684` | also wrong (`212191068`) |
| | account | `260610388494` | `260610388464` | right |
| | check number | `9298` | `6268` | right |
| 9. development-0038-01 | account | `9915253` | `9615253` | right |

All three photos are upside down. In each, the words crop read the amount right, so the primary measure fails only on the MICR fields. The crop is cut upright from the upside-down photo, so the MICR line in it is upside down, and a 9 seen that way reads as 6.

**Suggestion:** turn the crop 180° when the model's MICR box lies above its amount boxes. On development that rule is right for all 165 checks with a MICR line.

### C. The words crop: a phrase skipped or the cents misread (3)

| Check | Written amount | Crop read |
| --- | --- | --- |
| 10. development-0029-00 | four hundred and ninety-one and 94 cents | four hundred and ninety-one cents |
| 11. development-0044-02 | THIRTY-SEVEN AND 42 CENTS | THIRTY-SEVEN AND 92 CENTS |
| 12. development-0048-00 (plain paper) | … TWENTY-NINE AND 42/100 | … TWENTY-NINE AND 43/100 |

In check 10 the crop is clear and the model jumped from the first "and" to the second, dropping "and 94". The other two are a handwritten cents digit misread. The whole-photo reading got all three right.

### D. The same wrong cents in both amounts (3)

| Check | Figures / words | Read as |
| --- | --- | --- |
| 13. development-0019-00 | `80.99` / EIGHTY AND 99 CENTS | `80.11` / EIGHTY AND 19 CENTS |
| 14. development-0023-02 | `20.72` / TWENTY AND 72 CENTS | `20.12` / TWENTY AND 12 CENTS (C right) |
| 15. development-0052-01 | `71 96/100` / … AND 96/100 | `71 76/100` / … AND 56/100 |

This is the cents error of report 05's group D, now read independently from two crops. The two crops do not copy each other. In 13 and 15 they disagree, which sends the check to review. In 14 both crops misread the 7 of 72 as a 1. All three fail in A too.

### E. A blurred MICR line (1)

16. **development-0040-00:**
    - Label: routing `288777841`, account `12285964`.
    - The MICR crop read routing `2285964` and account `62867778416`: the two fields run together.
    - The whole-photo reading had the routing wrong too (`286778416`).
    - The line is blurred, and the crop's reading runs the fields together.
    - The wrong routing number fails its check digit (it has only seven digits), so it could be flagged.

### F. The year (2)

17. **development-0007-01:** `Sept. 12, 2027` read as `Sept. 12, 2021`.
18. **development-0050-01:** `NOVEMBER 18, 2026` read as `NOVEMBER 18, 2016`.

The year hole described above. 17 of the 32 date errors are of this kind.

### G. Memo words never seen in training (2)

19. **development-0010-01:** `points` read as `plants`.
20. **development-0001-00:** `surface` read as `state`.

Both are CVL memo words from the evaluation half. The model answers with a word it has seen in training memos ("plants" appears in "plants and animals"). Payees show the same pull: `RONALD HAMILTON` as `ROLAND HAMILTON`, `dover florist` as `lover florist`. There are 20 payee errors against 25 in report 05.

## What the errors suggest

**When reading:**
1. **Turn upside-down crops upright.** The model's boxes tell the orientation without fail on development. Rotating the crops costs nothing and would recover the three group-B errors. The same signal could turn the whole photo upright before the full reading, which is still 3 of 7 on upside-down photos.
2. **Keep the reading margin.** The bare box misses part of the figures on 49 of 180 checks; with the margin, none.
3. **The routing check digit.** All three wrong routing numbers in B fail it, as in report 05.
4. **Keep the other amount out at reading time too.** Use the shrink rule from training with the model's own box for the other amount. Today a quarter of the words crops show part of the figures. It has not led to copying, but training never showed that, and the rule costs nothing.

**In training and the generator:**

5. **The figures crop is the weak step.** It accounts for 18 of the 21 extra honest reviews. Two things to try:
   - Check the generator's digit shapes for the hands that produced groups A and D. Some 9s, 6s, 7s and 8s cannot be read alone.
   - Raise the figures crop's share, or its upscaling, in training.

   Bringing back the whole-photo figures when they disagree with the crop would also bring back the copying, so it is not a fix.
6. **Years.** As long as 2026 and 2027 are held out and 2020–2025 and 2028–2029 are in, the model learns that "202" is never followed by 6 or 7. See the question below.
7. **Memo vocabulary.** CVL memos come from 42 phrases, 24 in training. The model learns those words and maps other handwriting onto them. A larger CVL word list for memos, still split in halves, would teach reading over recall, as the coined payees do for names.
8. **More passes are unlikely to fix copying in the whole-photo reading.** It copies as often as in report 05 despite twice the one-digit mismatches. The crops are what work.

## Questions for the project owner

1. **Training years.** Development and probe dates are all 2026 or 2027. Training now covers 1990–2025 and 2028–2040, so after "202" it sees every last digit except 6 and 7. Half the remaining date errors are that hole: 2027 read as 2021, 2026 as 2016. Should the next training set:
   - keep the hole, so that dates measure reading years never seen, which this model mostly cannot;
   - add 2026 and 2027 to training, so that development dates measure ordinary reading;
   - or keep the four-digit years out but let "26" and "27" appear in some other place, such as amounts or addresses?
2. **Which reading to serve while the figures crop improves.** On development and the probes:
   - Mode B lets through 1 in 1,000 mismatched checks, against 57 for mode A.
   - Mode B sends 21 of 171 honest checks to review, against 6 for mode A.
   - Mode B takes 2.1 s per check, against 1.0.

   Is the extra review load acceptable for now, or should the next brief aim to bring B's honest-review rate down before it is used?
3. **The dot fix and the frozen evaluation sets.** The i dots and t bars are now kept in training words but not in development, probe or test words, which still use the old cleaning. Development memos with an i are therefore drawn differently from what training now sees. Should the evaluation sets be re-rendered with the fix (new hashes) in a later brief, or stay as they are?

## Deviations

- **The calibration manifest was read once.** To check that the probes did not change, I re-rendered them to a scratch folder. The renderer takes the probe units from the end of the calibration manifest, so it opened that manifest. The brief allows only the manifest the training render needs. The scratch output matched (same hash, all 1,000 images identical) and was deleted. No calibration labels or images were opened.
- **`sets.sha256`** was edited by hand on the training line only, so that the test and calibration labels were not read to recompute their hashes.
- **The Node tests** (`node/`) were not run: `npm` is not installed in this environment.
- **The first development generation** shared the CPU for about a minute with a local chart build. It was rerun on an idle machine, with identical outputs, and the rerun's timings are reported. The first run is kept as `runs/06/generate/qwen3-vl-2b/development-first.jsonl`.
- **The old training set** is still on disk as `data/sets/training.05`, uncommitted, and can be deleted.

## Files

- **Code:**
  - `checkgen/`: the generator changes;
  - `training/crops.py`: boxes, crops, margins;
  - `training/reading.py`: token limits, the repetition stop, locate parsing, the merge;
  - `training/examples.py`, `training/train.py`, `training/generate.py`, `training/evaluate.py`.
- **Tests:**
  - `tests/test_generator_06.py` (19): the generator changes, and the evaluation sets' draws unchanged;
  - `tests/test_crops_06.py` (19): crop reading;
  - `tests/test_training.py`: updated for the five tasks.
- **Uncommitted:**
  - `data/sets/training/`: the new training set;
  - `models/06/qwen3-vl-2b/adapter` and `adapter-pass1`;
  - `runs/06/train/qwen3-vl-2b/`: `log.jsonl` per step, `micro.jsonl` per example, `summary.json`;
  - `runs/06/generate/qwen3-vl-2b/`: every step's output, with run summaries;
  - `runs/06/eval/`: `results.json`, `tables.md`, `scores.json`, `errors-B.jsonl`;
  - `runs/06/viz/`: a local page of the training curves and examples.
