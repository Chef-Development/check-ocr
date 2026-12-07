# Report 07: why digits are misread, and the reading fixes

All numbers come from the training, development and probe sets. **They are development results, not test results.** The test set, the calibration set and their manifests were not read. The model was not retrained and the generator was not changed: `checkgen/` is untouched, and the remedies in Part 2 live in the audit code only.

## Result

- **The reading fixes work.** Mode D is the three-step reading with the three fixes of Part 1. Against report 06's modes on development:

  | | A: whole photo | B: three steps (report 06) | D: three steps, fixed |
  | --- | --- | --- | --- |
  | Primary, 165 standard checks | 153 | 153 | **156** |
  | Primary, 15 plain-paper checks | 15 | 14 | 14 |
  | Primary, 7 upside-down photos | 3 | 4 | **7** |
  | Probes that slip through (of 1,000) | 57 | 1 | 1 |
  | Honest checks sent to review for their amounts (of 171) | 6 | 21 | 20 |
  | Seconds per check | 1.02 | 2.11 | 2.26 |

  - The gain is all from turning upside-down photos upright, which the model's boxes detect without a miss on all 180 development checks and all 1,000 probes.
  - Keeping the other amount out of the crops changed no development reading. On the probes it added 9 checks read exactly as written, net of the crops it now clips.
- **The accept decision.** 127 of the 165 standard development checks pass. 126 of those have routing, account and amount all correct. The one that passed with an error is a 7 read as 1 in both amount crops (a cents value of 72 read as 12). One probe in 1,000 passes, the same one that slips through.
- **The digits limit is mostly the generator, and one rule causes most of it.** A small classifier reads unseen writers' NIST digits right 99.73% of the time. Re-inked by the generator, the same digits are read 98.60% of the time: five times the error.
  - **Cause:** the rule that fills "pinholes" smaller than a stroke width squared. It closes the loop of 28.5% of all 6s, 20% of 8s and 8% of 9s. NIST loops are often that small, or filled with ink outright, and thinning then reduces the filled loop to a line: a 9 becomes 7, 1 or a hook, an 8 becomes "r" or "S", a 6 becomes "L".
  - **Best remedy, measured in the audit code:** draw the solid parts of the source solid. It recovers 63% of the digit loss.
- **Development errors by cause.** Of the 31 wrong fields on the error sheets, 15 are characters the generator made unreadable, 3 are NIST characters already ambiguous, 8 are readable but misread, 5 are blurred, and none is a wrong label or upside down.
- **NIST label noise is small.** At least 0.04% of digit labels and 0.12% to 0.14% of letter labels are wrong, judged from the classifier's confident mistakes.
- **Tests:** `python -m unittest` ran 205 tests: **OK** (176 from earlier briefs, 29 new). `torch.__version__` is still `2.9.1+rocm7.2.1`; nothing was installed. The Node tests were not run (`npm` is not installed) and `node/` did not change.

## Part 1: the reading fixes

### What mode D does

The steps are as in mode B: the whole photo with the full prompt, the whole photo with the locate prompt, then the three crops. Then:

1. **Upright first** (`reading.upside_down`).
   - **The rule:** when the model's MICR box lies above its amount boxes (its centre higher than either amount's centre), the photo is upside down.
   - **Plain paper** has no MICR box. There the figures box lying left of the written-amount box means upside down: upright, the figures sit at the right end of the payee line and the written amount starts at the left. On all 19,587 training checks with both amounts, this holds exactly when the photo is upright (label boxes, no exceptions).
   - **No rule applies** when there is no MICR box and only one amount box. The photo is then read as it is. This did not happen on development or the probes.
   - **A turned photo** is read again from the start on the photo turned by 180 degrees: whole photo, locate, crops. It is turned only once. The second locate is recorded, and it never again said "upside down".
2. **Keep the other amount out** (`reading.reading_rects`, `crops.clear_reading_rect`).
   - Each amount crop starts from the reading margin. Its margins shrink by training's steps (¾, ½, ¼, 0) until the crop no longer touches the model's own box for the other amount.
   - That box is the model's upright rectangle, not the label's tilted four-point box. On a tilted photo the two upright boxes can overlap even where the text does not. When even the bare box touches the other amount, the bare box is read: that is the best crop there is, and it is recorded.
   - The MICR crop keeps its full margin, as in training.
3. **Two readings of the bank numbers** (`reading.bank_readings`). The routing, account and check numbers are kept from the whole-photo reading and from the MICR crop. The crop's reading is served, and whether the two agree is recorded. On a turned photo, the whole-photo reading is the one of the turned photo.

Report 06's modes A and B are scored from report 06's own runs (`runs/06/generate`). Mode D's run read the whole photo again as its first step, and all 180 development outputs were identical to report 06's.

### Development, standard checks (165)

| Measure | A: whole photo | B: three steps (report 06) | D: three steps, fixed |
|---|---|---|---|
| **Primary: routing, account and amount** | 92.7% (153) | 92.7% (153) | **94.5% (156)** |
| Routing number (exact) | 98.2% (162) | 98.2% (162) | 99.4% (164) |
| Account number (exact) | 98.8% (163) | 97.0% (160) | 98.8% (163) |
| Check number (exact) | 100.0% (165) | 97.6% (161) | 99.4% (164) |
| Amount (words, else figures) | 95.2% (157) | 95.8% (158) | 95.8% (158) |
| Figures, by value | 92.7% (153) | 87.3% (144) | 87.9% (145) |
| Figures, exact text | 92.1% (152) | 87.3% (144) | 87.9% (145) |
| Words, by value | 95.2% (157) | 96.4% (159) | 96.4% (159) |
| Words, exact text | 93.9% (155) | 95.8% (158) | 95.8% (158) |
| Date, by value | 82.4% (136) | 82.4% (136) | 83.0% (137) |
| Date, exact text | 81.8% (135) | 81.8% (135) | 82.4% (136) |
| Payee (folded) | 89.1% (147) | 89.1% (147) | 91.5% (151) |
| Payee, exact | 87.9% (145) | 87.9% (145) | 90.3% (149) |
| Payer name (folded) | 100.0% (165) | 100.0% (165) | 100.0% (165) |
| Payer address (folded) | 89.1% (147) | 89.1% (147) | 89.7% (148) |
| Bank name (folded) | 95.8% (158) | 95.8% (158) | 97.6% (161) |
| Memo (folded) | 84.2% (139) | 84.2% (139) | 84.2% (139) |
| Memo, exact | 83.6% (138) | 83.6% (138) | 83.6% (138) |
| Signature present | 100.0% (165) | 100.0% (165) | 100.0% (165) |
| Invalid output | 0 | 0 | 0 |
| Seconds per check | 1.02 | 2.11 | 2.25 |

### Development, plain-paper checks (15)

| Measure | A | B | D |
|---|---|---|---|
| **Primary** | 15 | 14 | 14 |
| Routing, account, check number | 15, 15, 15 | 15, 15, 15 | 15, 15, 15 |
| Figures, by value | 14 | 14 | 14 |
| Words, by value | 15 | 14 | 14 |
| Words, exact text | 15 | 13 | 14 |
| Date, payee, memo | 12, 13, 13 | 12, 13, 13 | 12, 13, 13 |
| Seconds per check | 1.09 | 2.00 | 2.34 |

The one plain-paper failure is report 06's "42/100" read as "43/100" by the words crop. Plain-paper checks keep the whole-photo bank numbers (no MICR box: 15 of 15).

### Primary measure by orientation, all 180

| Photo | A | B | D |
|---|---|---|---|
| Upright (173) | 165 | 163 | 163 |
| Upside down (7) | 3 | 4 | **7** |

### What each fix changed

**Upright first.**
- **Detection:** the rule turned exactly the 7 upside-down development photos (6 by the MICR rule, 1 plain-paper photo by the amounts rule) and kept the other 173. On the probes it turned exactly the 34 upside-down photos and kept the other 966.
- **Development:** on the 7 turned checks, against B:
  - the primary measure gains 3: development-0009-02, -0038-01, -0040-01, report 06's group B;
  - routing +2, account +3, check number +3, figures +1;
  - because the whole photo is read again upright, payee +4, date +1, bank name +3;
  - memo −1: development-0033-01, whose memo was right only upside down.
- **Probes:** on the 34 turned probes, both amounts read exactly as written goes from 23 to 29, routing from 23 to 34, account from 22 to 34.

**Keeping the other amount out.** The share of words crops that show part of the figures falls by half, and none shows all of them any more:

| Words crops showing the figures | Development, B | Development, D | Probes, B | Probes, D |
| --- | --- | --- | --- | --- |
| Any part | 54 of 179 | 24 | 264 of 998 | 132 |
| More than half | 23 | 5 | 119 | 31 |
| All of it | 5 | 0 | 26 | 0 |
| Figures crops showing the words | 19 of 180 | 1 | 122 of 1,000 | 14 |

- **The price:** crops cut tighter. On development, 159 of 180 figures crops and 165 of 179 words crops still hold the whole field (B: all). On the probes, 891 of 1,000 and 901 of 998.
- **The bare box:** on 24 development checks and 125 probes, even the bare box touches the other amount's box, because the model's upright boxes of tilted lines overlap. The bare box is read there.
- **Development:** not one reading changed against B.
- **Probes:** on the 264 probes whose amount crops shrank, both amounts read exactly as written goes from 212 to 221. Of the 105 figures crops that now clip part of the field, the change fixed 5 readings and broke 2. Of the 94 clipped words crops, it fixed 1 and broke none. On the 702 probes whose crops did not change, the count went from 599 to 601: that is batching noise.

**Two readings of the bank numbers** (development, 165 checks with a MICR line):

| Field | Agree | … both right | … both wrong | Differ | Crop right | Whole photo right | Neither |
|---|---|---|---|---|---|---|---|
| Routing | 163 | 163 | 0 | 2 | 1 | 0 | 1 |
| Account | 163 | 163 | 0 | 2 | 0 | 2 | 0 |
| Check number | 164 | 164 | 0 | 1 | 0 | 1 | 0 |

When the two readings agree they were never wrong. When they differ, the served crop reading is right only once in five: two blurred MICR lines (development-0040-00, -0051-01) are read better from the whole photo. The accept rule sends every disagreement to review, so this costs reviews, not errors. On the probes the readings differ on 3 routing, 1 account and 2 check numbers.

### Probes (1,000, every one mismatched)

| Outcome | A | B | D |
|---|---|---|---|
| **Sent to review** | 943 | 999 | **999** |
| **Slips through** | 57 | 1 | **1** |
| Both as written | 805 | 834 | 851 |
| Figures copied from the words | 36 | 1 | 1 |
| Words copied from the figures | 16 | 0 | 0 |
| Agree on a third value | 5 | 0 | 0 |
| Disagree, but not as written | 132 | 156 | 141 |
| One amount does not parse | 6 | 9 | 7 |

By kind (review / slips through / both as written, of 250 each):

| Mismatch | A | B | D |
|---|---|---|---|
| One digit changed | 224 / 26 / 203 | 249 / 1 / 206 | 249 / 1 / 212 |
| Two digits swapped | 236 / 14 / 205 | 250 / 0 / 217 | 250 / 0 / 222 |
| Factor of ten | 244 / 6 / 200 | 250 / 0 / 203 | 250 / 0 / 209 |
| Cents differ | 239 / 11 / 197 | 250 / 0 / 208 | 250 / 0 / 208 |

The slip is still `probes-0277-00`: figures "75.73" read as "70.73", which happens to equal the words. It is a misread, not a copy. No output was invalid in any mode.

### Honest checks sent to review for their amounts

Of the 171 development checks whose two amounts honestly agree:

| | A | B | D |
|---|---|---|---|
| Sent to review | 6 | 21 | 20 |
| … figures wrong | 6 | 18 | 17 |
| … words wrong | 2 | 5 | 5 |

The fixes do not touch this cost. It is the figures crop misreading digits, and Part 2 is about why.

### The accept decision

A check **passes** when:
- the routing number passes its check;
- the whole-photo and crop readings of routing and account agree;
- the two amounts parse and agree;
- the date parses;
- the payee is present;
- the signature is present.

Plain-paper checks never pass (`reading.accept`; `rules.routing_valid` is a port of Node's `routingValid`).

**Development, 165 standard checks:**

| | |
| --- | --- |
| Pass | **127** |
| … with routing, account and amount all correct | **126** |
| … with an error | 1 |
| Sent to review | 38 |

**The pass with an error:** development-0023-02.
- **Figures and words:** `20.72` and "TWENTY AND 72 CENTS", read as `20.12` and "TWENTY AND 12 CENTS".
- **The cause:** both crops read the 7 as 1. The photo has motion blur, and the writer's 7 has a short top bar. Two independent crops making the same misread is the one case agreement cannot catch. The whole-photo reading makes the same error.

**Why the other 38 did not pass** (a check can have several reasons):

| Reason | Checks | … of which routing, account and amount were right |
| --- | --- | --- |
| Amounts disagree | 26 | 21 |
| Date does not parse | 8 | 7 |
| No signature | 6 | 4 |
| No payee | 2 | 2 |
| Routing readings differ | 2 | 1 |
| Account readings differ | 2 | 0 |
| Routing check fails | 1 | 0 |
| An amount does not parse | 1 | 0 |

- Eight of the 38 are mismatched on purpose.
- Six are unsigned checks. Five of the 8 date reasons and both payee reasons are checks where that field is blank, so those are right to go to review; only 3 have a date that was misread.
- The rule checks dates, payees and memos for presence only. Among the 127 passes, 20 have the date read wrong and 9 the payee.

**Probes:** 1 of 1,000 passes (`probes-0277-00`, above). The other 999 fail on the amounts, and some on other rules too.

### Speed

| | Seconds per check |
| --- | --- |
| D, all 180 development checks | 2.26 |
| D, the 173 upright checks | 2.07 |
| D, the 7 turned checks | 7.08 |

The turned checks are slow because each was read again in a batch of one. A server would collect turned photos into a batch. The development run had the machine to itself. The probe run shared the GPU and CPU with the audit's classifiers, so its timings are not reported.

## Part 2: can the drawn digits be read?

### The measure

`audit/legibility.py`:
- **Writers:** the 1,536 NIST writers of the training manifest, split by a hash of the writer's ID. 75% train the classifier; 25% (390 writers) test it.
- **Samples:** every digit box and both alphabet boxes of these writers:

  | Alphabet | Samples | Test samples |
  | --- | --- | --- |
  | Digits | 178,937 | 45,618 |
  | Capitals | 36,650 | 9,299 |
  | Lowercase | 36,548 | 9,176 |
- **Versions.** Each version is drawn the way `compose_print` draws one character: the writer's size, slant and width, its size jitter, and `hw.warp`. The warp's draws are shared by every version that warps, so versions differ only in what they are named for.
  - **original:** the NIST image.
  - **strokes:** `strokes.from_image` re-inked with a plain pen, no warp. The plain pen is the training set's median width (0.38 mm), solid, fitted to the character by the generator's rules: under an eighth of the cap height, and thin enough to keep its smallest loop open.
  - **warp:** the same, drawn with the warp, slant and width.
  - **ballpoint, gel, felt:** the warp version with that kind of pen, drawn as `sample_pen` draws it (width, density, grain, felt blur) and fitted.
  - **thinnest, thickest:** the warp version with the training set's 1st and 99th width percentiles (0.25 and 0.59 mm), fitted.
- **Classifier input:** each version is cropped to its ink, scaled to 28 pixels on its long side and centred in 32 × 32. That is about a figure's size in the photo the model reads.
- **Classifier:** a small CNN (five conv layers), trained 10 epochs with shifts of up to two pixels, per version and alphabet, with two seeds. It is trained and tested on the same version.

### Legibility table

Accuracy on unseen writers, mean of two seeds (seeds within 0.1 points on digits, within 0.4 on letters):

| Version | Digits | Capitals | Lowercase |
|---|---|---|---|
| original | **99.73%** | **98.40%** | **94.54%** |
| strokes (no warp) | 99.06% | 97.81% | 92.58% |
| warp | **98.60%** | **97.01%** | **91.03%** |
| ballpoint | 98.58% | 97.02% | 91.05% |
| gel | 98.71% | 96.97% | 92.14% |
| felt | 98.76% | 97.03% | 92.68% |
| thinnest | 98.63% | 96.99% | 90.82% |
| thickest | 98.78% | 96.92% | 92.54% |

In error, the generator's digits are 5.2 times as hard to read as the originals (1.40% against 0.27%), capitals 1.9 times and lowercase letters 1.6 times. The two steps lose about equal shares: reduction to strokes 0.67 points of the digits' 1.13, and the warp 0.46. The pen hardly matters for digits: kinds and widths differ by 0.2 points, thicker slightly better. For lowercase a gel, felt or thick pen is 1.3 to 1.9 points better than the thinnest, because of the i dot (below).

**Confusions that grow most against the original** (count in the version / in the original, 45,618 test digits):

| Version | Digits | Capitals | Lowercase |
| --- | --- | --- | --- |
| strokes | 8→0 32/0, 8→1 30/0, 9→7 25/3, 0→1 19/0 | O→D 13/5, V→Y 11/4, B→O 4/0, F→P 4/0 | i→l 92/43, e→c 35/7, g→q 87/70, c→e 17/3 |
| warp | 9→7 43/3, 8→0 38/0, 6→1 38/0, 8→1 35/0, 9→1 24/0 | O→D 20/5, K→X 13/4, V→U 10/5, R→A 5/0 | i→l 105/43, e→c 45/7, g→q 96/70, c→e 24/3 |
| thinnest | 8→0 36/0, 9→7 38/3, 8→1 35/0, 1→6 35/1 | O→D 17/5, K→X 11/4, V→U 12/5 | i→l 123/43, e→c 44/7, g→q 96/70 |
| thickest | 8→0 31/0, 1→6 25/1, 4→9 28/4, 6→1 23/0 | O→D 15/5, K→X 12/4, V→Y 11/4 | e→c 38/7, g→q 94/70, c→e 23/3, i→l 52/43 |

The digit confusions that grow are exactly the development error sheets' 9→7, 9→1, 8→1, 6→1: a loop gone.

### Where the loss happens

**Diagnostic versions** (no warp, so each compares with "strokes"):

| Version | Digits | Capitals | Lowercase |
|---|---|---|---|
| original | 99.73% | 98.40% | 94.54% |
| mask: binarised and cleaned, not thinned | 99.74% | 98.41% | 94.63% |
| strokes without the pinhole rule | 99.49% | 98.00% | 93.52% |
| strokes (the generator) | 99.06% | 97.81% | 92.58% |
| strokes at the source's own size and stroke width | 98.99% | 97.91% | 92.08% |

- **Binarising and dropping specks loses nothing** (mask = original).
- **The loss is in thinning and re-inking, and most of it is one rule.** `strokes.fill_pinholes` fills every enclosed gap smaller than a stroke width squared before thinning, to remove scanning noise. Without it, the strokes version loses 0.24 points instead of 0.67 on digits.
- **The pen's width is not the cause.** Re-inking the skeleton at the source's own stroke width loses as much as the plain pen.

**Loops at each step,** for the test writers' 0, 6, 8 and 9. The table gives the share that still has the loops its class needs (one, or two for 8):

| Digit | Source image | After the pinhole rule | Skeleton | Drawn | Seen at 32 px: original | Seen at 32 px: drawn |
|---|---|---|---|---|---|---|
| 0 (4,529) | 92.6% | 90.9% | 90.9% | 91.4% | 92.4% | 91.8% |
| 6 (4,561) | 86.5% | **58.0%** | 58.0% | 58.3% | 84.3% | 59.0% |
| 8 (4,504) | 75.2% | **55.1%** | 55.1% | 56.6% | 73.3% | 58.4% |
| 9 (4,504) | 83.6% | **75.7%** | 75.7% | 77.2% | 83.6% | 78.5% |

By cause:
- **Loops that fill:** the pinhole rule closes the loop of 28.5% of all 6s, 20% of 8s and 8% of 9s. NIST writers often close a 6 or 9 with a loop a few pixels across.
- **Ink-filled loops:** the source image already has no open loop in 13% of 6s, 25% of 8s and 16% of 9s. The loop is filled with ink, or left open. A human or the classifier still reads a filled loop as a loop (accuracy on originals is 99.7%), but thinning turns it into a line.
- **Thinning and the pen** lose no further loops. The pen's loop rule works as designed for the loops it is told about.
- **The warp** (about 0.46 points on digits, 0.80 on capitals) turns K into X, O into D and V into U or Y. Every NIST character is drawn many times, so it was made to look different each time.
- **Lost dots:** a lowercase i loses to l (43 → 105, 123 with the thinnest pen). The i dot is a solid blob in the source; thinned, it becomes one point and is drawn one pen width across, too small at x-height scale. The e's small eye goes to the pinhole rule (e→c 7 → 45).
- **Strokes that merge or break:** no separate effect found. The cleaned mask reads as well as the original, and thinning keeps topology.

### Remedies, inside the audit code only

| Remedy (on the warp version) | Digits | Capitals | Lowercase | Share of the digit loss recovered |
|---|---|---|---|---|
| none (the generator) | 98.60% | 97.01% | 91.03% | |
| **Solid parts drawn solid** | **99.31%** | **97.32%** | **92.57%** | **63%** |
| Pinhole rule off | 99.24% | 97.23% | 92.50% | 57% |
| Both | 99.28% | 97.18% | 92.50% | 60% |
| Pen fitted harder (loops at least 3 pen widths, stroke under 1/10 of the cap) | 98.68% | 97.03% | 91.76% | 7% |
| No `hw.warp` (slant, width and size jitter kept) | 98.95% | 97.60% | 92.29% | 31% |

For capitals the shares are 22% (solid), 16% (pinhole rule off), 42% (no warp); for lowercase 44%, 42% and 36%.

- **Solid parts drawn solid** (`legibility.v_solid`): parts of the source ink much thicker than a stroke are drawn as filled shapes, warped and placed with the strokes. They are found after the pinhole rule, as the ink deeper than ¾ of a stroke width from its edge, grown back to the edge. This covers both causes above: a filled loop and a pinhole-filled loop both stay a blob, and a blob reads as a loop.
- **Pinhole rule off** is simpler but has a side effect in the real generator. The pen is thinned to keep the smallest loop on the check open, so scanning pinholes would then thin the pen of the whole check.
- **Skip samples that lack a loop:** a 0, 6, 8 or 9 whose generator strokes have fewer loops than its class needs is not used. It is measured on the test digits it would keep:

  | | Error on all test digits | Error on the kept ones | Original, same samples |
  |---|---|---|---|
  | Generator | 1.37% | 0.75% | 0.22% |
  | With solid parts | 0.67% | 0.54% | 0.22% |

  - **The gain:** combined with solid parts, the loss falls from 0.41 to 0.32 points.
  - **The cost:** 30% of all 0, 6, 8 and 9 samples go, and 48 of the 390 test writers (12%) are left with no usable 6, 8 or 9. Those would have to be borrowed from donors.
  - (This table uses the two seeds' averaged probabilities, so its first column differs by 0.03 points from the table above.)

**What the loss means for a figures string.** Each digit's class accuracy is multiplied over the digits of each of the 165 standard development figure strings (5.05 digits on average). This is the expected share of strings whose every digit a reader can make out:

| Version | Strings fully legible |
| --- | --- |
| original | 99.0% |
| generator (warp, plain pen) | 94.1% |
| … with solid parts drawn solid | 97.3% |
| … with the pinhole rule off | 97.0% |
| … without `hw.warp` | 95.3% |

The model's figures crop reads 87.9% of the same strings right (mode D). About 5 of its 12-point shortfall is the generator drawing digits that cannot be read alone. The other 7 points are the model and the photo, as the error sheets show next.

## Error sheets

**The sheets.** `runs/07/errors/` holds 6 JPEGs, 2,400 pixels wide:
- figures-1 to figures-3: 21 rows;
- words-1: 7 rows;
- routing-1: 1 row;
- account-1: 2 rows.

**Each row** shows:
- the crop mode D read, cut again exactly as it was, from the turned photo where the photo was turned;
- the label and the output;
- the pen and the photo's blur;
- for the MICR rows, both readings.

**For figures and for written amounts with digits,** each digit's NIST image sits beside the digit as drawn on the flat check. The NIST sources come from re-rendering each check with the generator's functions wrapped so they record what they draw (`audit/trace.py`). Every one of the 25 re-rendered photos was byte-identical to the one in the set, so the sources are the checks' own.

**Count by cause** (31 wrong fields on 27 checks):

| Cause | Figures | Words | Routing | Account | All |
|---|---|---|---|---|---|
| Unreadable as drawn: the generator lost a loop or a part | 12 | 3 | | | **15** |
| Unreadable as drawn: already ambiguous in the NIST image | 3 | | | | **3** |
| Readable but misread | 5 | 3 | | | **8** |
| Wrong label | 0 | 0 | | | **0** |
| Upside down | 0 | 0 | 0 | 0 | **0** |
| Blurred | 1 | 1 | 1 | 2 | **5** |
| Other | | | | | **0** |

- **The generator lost a loop or a part:**
  - figures 0005-02, 0019-00, 0027-00, 0027-01, 0052-01, 0052-02: a 9 with a filled or small loop drawn as 1, 7 or a hook;
  - figures 0019-00, 0027-01, 0034-02: a solid 8 drawn as "r", "ᒥ" or "S";
  - figures 0029-02, 0035-02: a 6 drawn as "L" or "+";
  - figures 0005-01: a 4 with a filled triangle, read as 9;
  - figures 0015-01: a 5 whose bowl collapsed to "r";
  - figures 0026-02: a 1 whose heavy foot thinned into a curl, read as 6;
  - words 0019-00 and 0052-01: a 9;
  - words 0048-00: a blot of a 2 drawn as "3".
- **Already ambiguous in NIST:** 0003-02 (a 0 written with an inward tail, read as 6), 0004-00 (an open 0, read as 6), 0006-02 (an 8 written like an S, read as 5).
- **Readable but misread:**
  - figures 0001-02 ("01/100" read as "00/100"), 0011-00 (a low decimal point dropped), 0017-00 (a 1 with a flag read as 8), 0023-00 ("21," read as "2,"), 0060-00 (a wide 6 read as "60");
  - words 0029-00 (the phrase "and 94" skipped), 0044-02 (a closed 4 read as 9), 0020-00 ("01" read as "00").
- **Blurred:** figures 0023-02, words 0023-02 (motion blur 3.6 pixels), and the MICR lines of 0040-00 and 0051-01 (defocus about 2 pixels plus motion blur 3.7 to 5.4 pixels).
- **The whole-photo reading gets 15 of the 21 figures right.** It sees the written amount beside the figures, which is the copying risk that mode D removes.
- **Upside-down errors are gone:** report 06's three were fixed by turning.

## Label noise

The classifier trained on original images was run on the test writers' originals. Every reading it gave with at least 99% confidence to another class (seeds averaged) was put on a sheet (`runs/07/legibility/noise/`) and judged by eye:

| | Test samples | All errors | Confident mistakes | Wrong label | Ambiguous or unreadable | The classifier's fault |
|---|---|---|---|---|---|---|
| Digits | 45,618 | 119 | 28 | 18 | 10 | 0 |
| Capitals | 9,299 | 141 | 21 | 13 | 8 | 0 |
| Lowercase | 9,176 | 491 | 17 | 11 | 6 | 0 |

**What the mistakes look like.** The wrong labels are plainly another character: a clear 3 labelled 5, a 9 labelled 7, an "m" in the W box, a "k" labelled h.

**The rate.** At least 0.04% of NIST digit labels are wrong (18 of 45,618), and at most all of the classifier's 0.26% errors. For capitals the range is 0.14% to 1.5%, for lowercase 0.12% to 5.4%. The upper bounds for letters are mostly honest confusions of isolated letters (O and D, g and q, i and l), not label errors.

**For a five-digit figures string,** wrong labels make at most about 1% of strings unreadable by any reader, and likely nearer 0.2%. On the error sheets no NIST label was wrong, and 3 of 21 figures errors were already ambiguous in the NIST image.

## What should change in the generator

In order of measured gain on digits, which are what the primary measure depends on:

1. **Keep loops: draw the solid parts of a character solid.** Error falls from 1.40% to 0.69% on digits (63% of the loss), 2.99% to 2.68% on capitals and 8.97% to 7.43% on lowercase; fully legible development figure strings rise from 94.1% to 97.3%. The simpler alternative, turning the pinhole rule off for characters, recovers 57%, but it would let scanning pinholes thin the pen of a whole check. Either way, the loop record (`Strokes.loops`) should count the solid parts, so the pen is fitted to them too.
2. **A smaller warp.** Removing `hw.warp` alone recovers 31% of the digit loss and 42% of the capital loss, the largest single gain for capitals (O→D, K→X, V→U). Only "no warp" was measured, and not combined with remedy 1. A smaller warp would keep some variety at part of the cost; the right size is untested.
3. **Skip digit samples whose strokes still lack the loops their class needs.** On top of remedy 1 it cuts the remaining digit loss from 0.41 to 0.32 points. It costs 30% of all 0, 6, 8 and 9 samples, and 12% of writers would borrow a 6, 8 or 9 from a donor (see the question below).
4. **Pens: no change for digits.** All kinds and widths are within 0.2 points, and fitting the pen harder gains 0.08. For lowercase, the i dot should be drawn at its source size, not as one pen-width point: i→l grows from 43 to 105 test errors with the plain pen and to 123 with the thinnest. This was not measured as a remedy.

**What would remain.** With remedy 1 alone:
- **Digits:** error 0.69% against 0.27% for the originals. The leftover confusions are 4→9 (closed 4s), 1→7, 1→6 and 6→1: thinning spurs and hooks at stroke ends, and the warp.
- **Figure strings:** 97.3% fully legible against 99.0%.
- **Capitals:** O→D and K→X, from the warp.
- **Lowercase:** i→l (dots), and g→q, which is common in the originals too (70 errors).

On development, the generator's lost loops explain 15 of 31 wrong fields. The other half is the model misreading legible characters (8), blur (5) and characters ambiguous at the source (3), which no generator change touches. A re-rendered training set (decision 3 of the brief) would also teach the figures crop on legible digits, which this audit cannot measure without retraining.

## Questions for the project owner

1. **Borrowed digits.** Skipping samples without their loops (change 3) leaves 12% of writers with no usable 6, 8 or 9, so those digits would come from donors of the same set, as missing letters already do. That mixes two hands in one check's figures more often. Is that acceptable, or should change 3 be left out and only change 1 made? Change 1 alone recovers 63% of the loss; change 3 adds about 8 more points.

## Deviations

- **Modes A and B** are scored from report 06's runs, not run again. Mode D's run re-read every whole photo, and all 180 development outputs were identical, so the comparison is like for like.
- **The probe run** shared the GPU and CPU with the audit's rendering and classifiers, so its timings are not reported. Greedy outputs do not depend on timing.
- **The trace** read the development manifest and the sealed seed to re-render 25 development checks in memory, as the renderer does. The brief allows the development manifest. Nothing was written to `data/`.
- **The classifiers** read the training manifest (the NIST writers' IDs) and the handwriting index, filtered to those writers.
- **The reject table** uses the two seeds' averaged probabilities, so its "all" column differs by up to 0.04 points from the per-seed means in the legibility table.
- **The error-sheet causes** are my judgement from the sheets, one cause per wrong field. Where a crop was both blurred and drawn without its loop, the loop is given as the cause, because the drawn digit is unreadable before any blur.

## Files

- **Code:**
  - `training/reading.py`: `upside_down`, `reading_rects`, `bank_readings`, `accept`;
  - `training/crops.py`: `clear_reading_rect`, `turned`;
  - `training/rules.py`: `routing_valid`;
  - `training/generate.py`: mode D;
  - `training/evaluate07.py`: scoring A, B and D, crop quality, the accept table, errors;
  - `audit/legibility.py`: versions, remedies, loop counts, classifier, tables;
  - `audit/trace.py`: the recording re-render;
  - `audit/sheets.py`: error sheets;
  - `audit/noise.py`: the confident-mistake sheets.
- **Tests:**
  - `tests/test_reading_07.py` (19): upright rule, clear crops, bank readings, accept, routing port, mode D merge, the trace changes nothing;
  - `tests/test_audit_07.py` (10): normalisation, writer split, versions, the pinhole rule closing a loop, solid parts.
- **Uncommitted:**
  - `runs/07/generate/qwen3-vl-2b/`: mode D, development and probes;
  - `runs/07/eval/`: `results.json`, `tables.md`, `errors-D.jsonl`, `scores-D.json`;
  - `runs/07/errors/`: the error sheets and `sources.json`, the NIST source of each drawn character;
  - `runs/07/legibility/`: images per version, classifier outputs, `tables.md`, `summary.json`, `loops.json`, `noise/`.
