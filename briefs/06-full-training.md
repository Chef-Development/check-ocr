# Brief 06: generator updates, crop reading, and full training

Run this in one fresh session. Stop when the report is written.

## Goal

Fix what report 05's errors point to in the training data, teach the model to find and re-read the fields that matter most, train on the whole training set, and measure again on the development checks and the probes.

## Decisions already made

- **Model:** the two models tied on development (166 and 167 of 180). By the rule set beforehand, the tie goes to `Qwen/Qwen3-VL-2B-Instruct`, which needs no custom-built code. Train only that one.
- **Training years (report 05's question):** widen them to 1990 through 2025 and 2028 through 2040. Training still never uses 2026 or 2027.
- **Single-amount prompts are dropped.** They did not stop copying, because both amounts are still in the picture. They are replaced by reading crops, where the other amount is not in the picture at all.
- The prompts for the new tasks are already in `node/prompts.json`: `full`, `locate`, `micr_crop`, `amount_numeric_crop`, `amount_written_crop`.

## Rules

- Same as brief 05: the repo's `.venv`, `HSA_ENABLE_DXG_DETECTION=1`, nothing committed from `data/`, `models/`, or `runs/`.
- Read the training, development, and probe sets only. Not the test set, the calibration set, or any manifest beyond what the renderer needs for training.
- The evaluation sets must not change. After the generator changes, re-render the development set to a scratch folder and confirm its `labels.jsonl` hash equals the one in `sets.sha256`. If it differs, find out why before going on.
- Run rendering and training in the background and pick up when they finish.

## Part 1: generator changes (training only)

1. **Years:** as decided above.
2. **Upside-down photos:** one training check in ten.
3. **Mismatches:** keep 20% of training checks mismatched, with half of them the one-digit kind and the rest split evenly.
4. **Figure layouts:** raise the share of the forms report 05 found misread: fractions over 100 with a space, "NO/100" and "XX/100", and the trailing dash.
5. **Payees:** build one training payee in five from random pronounceable syllables, so the model learns to copy letters and not to recall words.
6. **The memo word "points":** both models misread it on every development check. Look at its CVL source images and labels, say what is wrong, and fix the cause if it is in our code. Do not change the development set.

Add tests for each, then render the training set again (19,968 checks) and update its hash in `sets.sha256`.

## Part 2: crop reading

The model learns four more tasks, each with its own prompt:

| Task | Input | Target |
| --- | --- | --- |
| `locate` | the whole photo | boxes for `micr_line`, `amount_numeric`, and `amount_written`, each `[x1, y1, x2, y2]` in thousandths of the image, or null if absent |
| `micr_crop` | the MICR line cut from the photo | `routing_number`, `account_number`, `check_number` |
| `amount_numeric_crop` | the figures cut from the photo | `amount_numeric` |
| `amount_written_crop` | the words cut from the photo | `amount_written` |

- A box is the upright rectangle around the label's four-point box.
- Crops are cut from the original photo, not from the downsized one, so the text in them is larger than in the whole-photo view. Scale each crop up to a sensible number of visual tokens and keep the same rule in training and in reading.
- In training, cut each crop from the label's box with a random margin and shift, so the model copes with imperfect boxes. A crop must never show the other amount: if the jittered box would reach it, shrink the margin.
- Each training check gives one example per pass, by a seeded choice that changes with the pass: `full` 40%, and 15% each for the four new tasks.

Reading a check then takes three steps: read the whole photo, locate the three boxes, read the three crops. The crop readings replace the whole-photo readings of the MICR fields and the two amounts. When a box is null or a crop reading is null, keep the whole-photo reading and record that.

## Part 3: train and measure

Train `Qwen/Qwen3-VL-2B-Instruct` for two passes over the full training set, with brief 05's settings unless the report gives a reason to change one. Lower the full prompt's token limit to 220, and stop a reading that repeats itself.

Measure on all 180 development checks, in three modes:

- **A:** the whole photo only;
- **B:** the three steps, with the model's own boxes;
- **C:** the three steps, with the label's boxes, to separate locating errors from reading errors.

And on all 1,000 probes, in modes A and B: how many are sent to review (the two amounts disagree, or one does not parse), and how many slip through (the amounts agree).

Also report how good the boxes are: for each of the three, the share of development checks where the model's box overlaps the label's by at least half, and the share where the crop from the model's box contains the whole field.

## Output

Write `reports/06-full-training.md` once, when everything is finished:

- What each generator change did, and what you found about "points".
- Training time, seconds per step, peak memory, and the loss curve.
- The development tables for modes A, B, and C beside report 05's Qwen3-VL-2B numbers: the primary measure, every field, invalid output, and seconds per check for the whole three-step reading. Standard and plain-paper checks separately.
- The probe results for A and B, by kind of mismatch.
- The box quality numbers.
- The twenty most instructive remaining errors in mode B, grouped by cause, and what they suggest.
- Questions for the project owner only if a decision is needed.

Commit the code, tests, `sets.sha256`, and the report to `main`, push, and stop.
