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

Sets (`checkgen/sets.py`): `training`, `calibration` (first 200 calibration units), `probes` (last 100 calibration units, every check mismatched), `test`, `development`. The holdout is refused until a later brief enables it. A check is a pure function of the set, the unit's position in its manifest, the check's index in the unit, and the sealed seed. `--clean` skips the camera step and writes 300 dpi PNGs. The first run builds a case-shape reference from the donor writers' alphabet boxes and caches it in `data/index/case_bank.npz`. The Node fixtures are regenerated with `python -m checkgen.amounts --fixture node/test/fixtures/amounts.json` and `python -m checkgen.dates --fixture node/test/fixtures/dates.json`.

## Training

```
export HSA_ENABLE_DXG_DETECTION=1
python -m training.train --model qwen3.5-2b --units 384           # adapter to models/05/<model>/adapter
python -m training.generate --model qwen3.5-2b --set development --prompts full     # or --prompts split
python -m training.generate --model qwen3.5-2b --base --set development --prompts full --subset one-per-unit
python -m training.generate --model qwen3.5-2b --set probes --prompts split --subset first200
python -m training.evaluate                                        # tables and errors under runs/05/eval/
```

- Prompts are read from `node/prompts.json` and the output key order from `node/pipeline.js`, so the model is trained on what the Node layer sends.
- Each image is capped at 1,280 visual tokens (`training/images.py`), the same in training and generation.
- `training/rules.py` is a Python port of `numericCents`, `writtenCents` and `isoDate`; `tests/test_training_rules.py` holds it to the Node fixtures.
- Only the training, development and probe sets can be opened (`training/sets.py`).
- On this machine (ROCm under WSL), the vision patch embedding runs as a matrix multiply, since MIOpen re-tunes the Conv3d for every image size. PyTorch's allocator is capped below the card's free memory, since an overflow otherwise spills into shared memory and the run stalls without an error.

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
