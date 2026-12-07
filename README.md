# check-ocr

Self-hosted check reader. A photo of a check goes in, structured fields come out through a Node.js layer, and any check that fails a rule goes to a person.

## Layout

| Path | Contents |
| --- | --- |
| `briefs/` | One task brief per build session |
| `reports/` | The report each session writes when it finishes |
| `node/` | Inference layer: rule checks, the model call, and the demo page |
| `checkgen/` | Check generator: handwriting index (`index.py`), sealed writer splits (`splits.py`), and the synthetic check renderer (`render.py`, see below) |
| `sets.sha256` | Check count and labels hash of each rendered set (the sets themselves stay private) |
| `training/` | LoRA fine-tuning, generation and scoring (`train.py`, `generate.py`, `evaluate.py`; see below) |
| `audit/` | Brief 07's audit: digit legibility per drawing step (`legibility.py`), error sheets (`sheets.py`, `trace.py`), NIST label noise (`noise.py`) |
| `tests/` | Python tests, run with `python -m unittest` |
| `scripts/` | GPU smoke and speed test (`smoke_finetune.py`) |
| `datasets.md` | Source, license, and checksum of every dataset used |
| `manifests.sha256` | Hash and size of each writer-split manifest (the manifests themselves stay private) |

## Check generator

```
python -m checkgen.fonts fetch                      # once: fonts into data/fonts/, hash-checked
python -m checkgen.render --set training --count 300 --per-unit 3 --out data/sets/sample
python -m checkgen.review --src data/sets/sample --out runs/samples
python -m checkgen.render --set development --out data/sets/development           # a whole set
python -m checkgen.render --set development --clean --out data/sets/development_clean
python -m checkgen.printsheet --src data/sets/development_clean --out data/print/development.pdf
python -m checkgen.sethashes training calibration probes test development development_clean
```

Sets (`checkgen/sets.py`): `training`, `calibration` (first 200 calibration units), `probes` (last 100 calibration units, every check mismatched), `test`, `development`. Some settings apply to the training set only (brief 06): years 1990–2025 and 2028–2040, one photo in ten upside down, half of the mismatches one changed digit, more of the harder figure layouts, one payee in five made of random syllables, and CVL words that keep their i dots and t bars. The evaluation sets keep their old settings and draws, so they render byte for byte as before. The holdout is refused until a later brief enables it. A check is a pure function of the set, the unit's position in its manifest, the check's index in the unit, and the sealed seed. `--clean` skips the camera step and writes 300 dpi PNGs. The first run builds a case-shape reference from the donor writers' alphabet boxes and caches it in `data/index/case_bank.npz`. The Node fixtures are regenerated with `python -m checkgen.amounts --fixture node/test/fixtures/amounts.json` and `python -m checkgen.dates --fixture node/test/fixtures/dates.json`.

## Training

```
export HSA_ENABLE_DXG_DETECTION=1
python -m training.train --model qwen3-vl-2b --passes 2                    # adapter to models/06/<model>/adapter
python -m training.generate --set development --modes ABC                  # whole photo, three steps (own boxes, label boxes)
python -m training.generate --set probes --modes AB
python -m training.evaluate                                                # tables and errors under runs/06/eval/
python -m training.generate --set development --modes D --out runs/07/generate/qwen3-vl-2b/development.jsonl
python -m training.evaluate07                                              # mode D beside A and B, under runs/07/eval/
```

- Five tasks, each with its own prompt in `node/prompts.json`: `full` (all twelve fields), `locate` (boxes for the MICR line and the two amounts, in thousandths of the image), and `micr_crop`, `amount_numeric_crop`, `amount_written_crop` (a crop of that field). Each training check gives one example per pass on a seeded task: full 40%, the others 15% each (`training/examples.py`).
- Reading a check takes three steps: the whole photo, then locate, then the three crops, whose readings replace the whole photo's MICR fields and amounts (`training/reading.py`). Where a box or a crop reading is missing, the whole-photo reading stays.
- Crops are cut from the original photo and scaled to about 256 visual tokens, the same rule in training and reading; in training their margins are random, and an amount crop never shows the other amount (`training/crops.py`).
- **Mode D** (brief 07), the fixed three-step reading: when the model's MICR box lies above its amount boxes (on plain paper, when the figures box lies left of the written amount), the photo is turned by 180 degrees and read again from the start; each amount crop is kept clear of the model's box for the other amount with training's shrink rule; and the routing, account and check numbers are kept from both the whole photo and the MICR crop, the crop's served, with whether they agree (`training/reading.py`). `reading.accept` is the first accept decision: routing check digit, the two readings of routing and account agree, the amounts parse and agree, a date, a payee and a signature; plain paper never passes.
- Prompts are read from `node/prompts.json` and the output key order from `node/pipeline.js`, so the model is trained on what the Node layer sends. The Node layer still sends only the full prompt.
- Each whole photo is capped at 1,280 visual tokens (`training/images.py`), the same in training and generation.
- `training/rules.py` is a Python port of `numericCents`, `writtenCents` and `isoDate`; `tests/test_training_rules.py` holds it to the Node fixtures.
- Only the training, development and probe sets can be opened (`training/sets.py`).
- On this machine (ROCm under WSL), the vision patch embedding runs as a matrix multiply, since MIOpen re-tunes the Conv3d for every image size. PyTorch's allocator is capped below the card's free memory, since an overflow otherwise spills into shared memory and the run stalls without an error.

## Audit (brief 07)

```
python -m audit.legibility build        # every training writer's NIST character in each drawn version, runs/07/legibility/
python -m audit.legibility train        # a small CNN per alphabet, version and seed: train writers vs unseen writers
python -m audit.legibility tables
python -m audit.sheets                  # error sheets of mode D under runs/07/errors/
python -m audit.noise                   # confident mistakes on original NIST images, for judging label noise
```

## Data policy

Nothing under `data/`, `models/`, or `runs/` is committed. Licensed handwriting datasets, evaluation sets and their labels, scraped images, and model weights stay on the training machine.

## Node.js layer

```
cd node
npm test
MODEL_URL=http://127.0.0.1:8080/v1 npm start
```

It needs Node 18 or later and has no dependencies. `MODEL_URL` points at any OpenAI-compatible model server.

Not built yet: server-side image preprocessing (the demo page resizes in the browser for now), the MICR reader, field confidence, and the evaluation tool. No accuracy number is reported until those exist.
