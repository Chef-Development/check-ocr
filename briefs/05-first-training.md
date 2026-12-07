# Brief 05: first training runs

Run this in one fresh session. Stop when the report is written.

## Goal

Train both candidate models on a quarter of the training set, and measure each on the development checks. This is the first evidence of whether the generated checks teach a model to read checks, so it is kept short on purpose. Full training comes in a later brief.

## Decisions already made

- Report 04's question: print business checks as they are (option 1). No change to the print file.
- The model prompts live in `node/prompts.json`. Training must read the prompt text from that file, so the model is trained on the exact prompts it will be served.

## Rules

- Use the repo's `.venv`, with `HSA_ENABLE_DXG_DETECTION=1` for anything that needs the GPU. `torch.__version__` must still contain `rocm7.2.1` after every install.
- Read the training, development, and probe sets only. Do not read the test set, the calibration set, or any manifest. Development results are for learning what to fix, and are never reported as test results.
- Adapters and logs go under `models/` and `runs/`, uncommitted.
- Run training in the background and pick up when it finishes. Do not sit in a wait loop.
- Small modules under `training/`, with tests that need no GPU and no real data.

## What to build

1. **Examples.** Each training check gives one example per pass, drawn by a seeded choice: the full prompt with all twelve fields as the target (60%), the figures-only prompt (20%), or the words-only prompt (20%). The target is JSON holding exactly the label's text, with null for absent fields. Key order follows `node/pipeline.js`.
2. **Images.** Cap each image at about 1,280 visual tokens through the processor's pixel limits, and use the same limits for training and generation. Report the token count and peak memory. If memory passes 14 GB, use batch size 1 with gradient accumulation.
3. **Training.** LoRA in half precision, vision tower frozen. For each model, put the LoRA on the linear projections of every language-model layer. For Qwen3.5-2B that means the attention projections of its 6 standard layers and the corresponding projections of its 18 linear-attention layers; say exactly which modules you chose. Use the same rank, learning rate, schedule, and seed for both models.
4. **Generation.** Greedy decoding, batched where the model allows. Parse the output as JSON and count anything else as invalid.
5. **Scoring.** A Python port of `numericCents`, `writtenCents`, and `isoDate` from `node/rules.js`, committed with a test that runs it against `node/test/fixtures/amounts.json` and `dates.json`, so both languages are held to the same cases. Score per check:
   - routing, account, and check number: exact digits;
   - amount: the parsed cents equal `amount_cents` (words first, figures if the words are absent);
   - date: the parsed date equals `date_iso`;
   - payee: equal after folding case and collapsing spaces, and also strict;
   - a null label counts as correct only when the output is null;
   - the primary measure: routing, account, and amount all correct. Plain-paper checks are scored separately.

## Runs

Train each model for one pass over the first 384 training units (4,992 checks):

- `Qwen/Qwen3.5-2B` on the fast path;
- `Qwen/Qwen3-VL-2B-Instruct`.

Then measure on all 180 development checks:

- each trained model with the full prompt alone;
- each trained model with the two amounts read by the figures-only and words-only prompts;
- each base model, untrained, with the full prompt, on one check per development unit (60 checks).

And on the first 200 probe checks, for each trained model in both modes: how often the two amounts come back as written (so they disagree), and how often one was copied into the other.

## Output

Write `reports/05-first-training.md` once, when everything is finished:

- The settings used, and the modules the LoRA covers in each model.
- For each run: training time, seconds per step, peak memory, final loss.
- One table per measure, models side by side: the primary measure, every field's accuracy, invalid JSON, and seconds per check. Give standard and plain-paper checks separately.
- The probe results.
- The twenty most instructive errors of the better model, as label against output, grouped by cause.
- What the errors suggest should change in the generator or the training, in plain language.
- Questions for the project owner only if a decision is needed.

Do not choose a model. Commit the code, tests, and report to `main`, push, and stop.
