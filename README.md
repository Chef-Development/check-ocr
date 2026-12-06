# check-ocr

Self-hosted check reader. A photo of a check goes in, structured fields come out through a Node.js layer, and any check that fails a rule goes to a person.

## Layout

| Path | Contents |
| --- | --- |
| `briefs/` | One task brief per build session |
| `reports/` | The report each session writes when it finishes |
| `node/` | Inference layer: rule checks, the model call, and the demo page |
| `checkgen/` | Check generator: handwriting index (`index.py`), sealed writer splits (`splits.py`), and the synthetic check renderer (`render.py`, see below) |
| `tests/` | Python tests, run with `python -m unittest` |
| `scripts/` | GPU smoke and speed test (`smoke_finetune.py`) |
| `datasets.md` | Source, license, and checksum of every dataset used |
| `manifests.sha256` | Hash and size of each writer-split manifest (the manifests themselves stay private) |

## Check generator

```
python -m checkgen.fonts fetch                      # once: fonts into data/fonts/, hash-checked
python -m checkgen.render --set training --count 300 --out data/sets/sample
python -m checkgen.review --src data/sets/sample --out runs/samples
```

A check is a pure function of the set, the unit's position in its manifest, the check's index in the unit, and the sealed seed. `--clean` skips the camera step. `node/test/fixtures/amounts.json` is regenerated with `python -m checkgen.amounts --fixture node/test/fixtures/amounts.json`.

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
