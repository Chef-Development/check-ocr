# Brief 02: model speed check, handwriting index, and writer splits

Run this in one fresh session. Stop when the report is written; do not start the check generator.

## Goal

1. Measure which 2B vision-language model runs fast enough on this GPU.
2. Index the downloaded handwriting by writer, and split the writers into the project's sets with no overlap.

## What report 01 established

- `Qwen/Qwen3.5-2B` fine-tunes on this GPU, but 18 of its 24 layers run on a slow reference path because `flash-linear-attention` and `causal_conv1d` are not installed. Measured: 2.66 s per training step at batch size 2, 12.55 GB peak, 2.4 generated tokens per second.
- NIST Special Database 19 and the CVL database are in `data/raw/`. GNHK is unavailable and is dropped. IAM is not available yet.

## Rules

- Use the repo's `.venv`. After every install, `torch.__version__` must still contain `rocm7.2.1`.
- Install only what the tasks need. Record additions in `requirements.txt`.
- `data/`, `models/`, and `runs/` stay uncommitted. Keep machine paths and usernames out of committed files.
- The repository is public. Never commit a manifest, a writer list, a seed, or anything else that reveals which writers are in which set. Commit hashes and counts only.
- Take dataset layouts and model loading details from each source's own documentation. Do not guess them.

## Task A: model speed (run on the GPU in the background while working on B and C)

Use `scripts/smoke_finetune.py` with its existing settings so the numbers compare with report 01. Add one measurement to it: generation of exactly 150 new tokens at batch size 1 with the cache on, reported as tokens per second, which is about the length of one check's output.

1. Rerun `Qwen/Qwen3.5-2B` as it is, for the new measurement.
2. Try to install `flash-linear-attention` and `causal-conv1d` so the fast path runs. Spend at most 20 minutes. If it works, rerun and record the numbers. If it does not, record the error and move on.
3. Download `Qwen/Qwen3-VL-2B-Instruct` and run the same test, with the LoRA on the same four attention projections in every language-model layer.

Report one table: model, path used, seconds per training step, peak GPU memory, tokens per second on the 150-token test, and trainable parameters. Do not choose a model.

## Task B: handwriting index

Write `checkgen/index.py`. It builds one index file under `data/index/` with a row per handwriting sample: dataset, writer ID, kind (digit, uppercase letter, lowercase letter, or word), label, and where the image is.

- **NIST SD19:** use the partition organised by writer. Index every digit and letter with its class.
- **CVL database:** index every word image with its transcription and text number. Mark the German text so it can be left out.
- **CVL Digit Strings:** download it from its official Zenodo record into `data/raw/`, add it to `datasets.md`, and index each string with its writer ID. Find out from the two datasets' own documentation whether its writers are the same people as the CVL database's and whether the IDs match.
- Check the totals (writers, samples per class) against each dataset's documentation and report any difference.

Report, without listing writer IDs:

- For NIST: the number of writers, and how many have at least 5 samples of every digit and at least 1 sample of every uppercase and lowercase letter. Those are the eligible writers.
- For CVL: the number of writers, the size of the English vocabulary, and how often each of these words appears per writer: the number words from "one" to "ninety", "hundred", "thousand", "and", "dollars", "cents", "no", "only".

## Task C: writer splits

Write `checkgen/splits.py`. The rules it must enforce:

- One eligible NIST writer supplies the digits and hand-printed text for a group of three checks. That writer is the unit of every set.
- A cursive writer (CVL) supplies payee and memo words. Each cursive writer belongs to exactly one set and may be paired with several NIST writers inside it.
- No writer ID appears in more than one set. If CVL Digit Strings IDs match CVL database IDs, the two travel together. If the documentation does not settle it, CVL Digit Strings writers go to training only.

| Set | NIST writers | CVL writers |
| --- | --- | --- |
| Holdout | 220 (200 standard, 20 plain-paper), in a fixed order | 60 |
| Test | 180 | 50 |
| Development | 60 (55 standard, 5 plain-paper) | 20 |
| Calibration | 300 | 30 |
| Training | all remaining eligible writers | all remaining |

Sealing:

- Generate the seed once from the operating system's random source, store it at `data/seal/seed.txt`, and never print or commit it. If the file already exists, reuse it.
- Write one manifest per set under `data/manifests/`.
- Commit `manifests.sha256`: the SHA-256 of each manifest file and the number of writers in each. Nothing else about the manifests is committed.
- Do not open or print the holdout manifest after writing it.

Tests, in `tests/`, run with `python -m unittest`. They use a fixed test seed and a small synthetic index, never the real seed or manifests. They show that no writer is in two sets, that set sizes are right, that only eligible writers are used, and that the same seed gives the same split.

## Output

Write `reports/02-model-speed-and-splits.md` once, when everything above is finished:

- The speed table from Task A.
- The index totals and coverage numbers from Task B, and what the documentation says about CVL Digit Strings writers.
- The set sizes from Task C and the result of the tests.
- Anything that had to be worked around.
- Questions for the project owner, in plain language, only if a decision is needed.

Commit the code, tests, report, `manifests.sha256`, `datasets.md`, and `requirements.txt` to `main`. Push if the machine can; if it cannot, say so in the last message. Then stop.
