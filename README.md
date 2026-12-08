# check-ocr

Self-hosted check reader. A photo of a check goes in, structured fields come out through a Node.js layer, and any check that fails a rule goes to a person.

## Layout

| Path | Contents |
| --- | --- |
| `briefs/` | One task brief per build session |
| `reports/` | The report each session writes when it finishes |
| `node/` | The reader: the three-step reading (`pipeline.js`), geometry (`geometry.js`), images (`images.js`, sharp), the decision (`rules.js`); the deposit gate (`deposit.js`) and its store (`store.js`); the server and the deposit page (`server.js`, `public/`); the evaluation tool (`evaluate.js`) and the deposit replay (`deposit-replay.js`) |
| `serving/` | The model server: the fine-tuned model behind the OpenAI chat-completions API (`server.py`) |
| `checkgen/` | Check generator: handwriting index (`index.py`), sealed writer splits (`splits.py`), and the synthetic check renderer (`render.py`, see below) |
| `sets.sha256` | Check count and labels hash of each rendered set (the sets themselves stay private) |
| `training/` | LoRA fine-tuning, generation and scoring (`train.py`, `generate.py`, `evaluate.py`; see below) |
| `audit/` | Brief 07's audit: digit legibility per drawing step (`legibility.py`), error sheets (`sheets.py`, `trace.py`), NIST label noise (`noise.py`); brief 08's: warp size and ceiling (`drawing.py`), gate sheets (`gate.py`), label comparison (`labels.py`) |
| `tests/` | Python tests, run with `python -m unittest` |
| `scripts/` | GPU smoke and speed test (`smoke_finetune.py`), the demo (`demo.sh`) |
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
python -m checkgen.sethashes training probes development development_clean   # brief 08: test and calibration are not rendered until the generator is frozen
```

Sets (`checkgen/sets.py`): `training`, `calibration` (first 200 calibration units), `probes` (last 100 calibration units, every check mismatched), `test`, `development`. Some settings apply to the training set only (brief 06): every year from 1990 to 2040 (brief 08; evaluation dates are 2026 and 2027), one photo in ten upside down, half of the mismatches one changed digit, more of the harder figure layouts, and one payee in five made of random syllables. CVL words keep their i dots and t bars in every set (brief 08). Since brief 08, parts of a sample much thicker than a stroke (ink-filled loops, blots) are kept as their centre region, filled and inked by the pen like a stroke (`strokes.solid_parts`), and small separate marks (i and j dots) are filled at the writer's own size (`strokes.mark_parts`); both are warped and placed with the strokes, and neither counts as a loop when the pen is fitted. The warp's size is `handwriting.WARP` times `WARP_SCALE`, chosen by measurement (report 08). The holdout is refused until a later brief enables it. A check is a pure function of the set, the unit's position in its manifest, the check's index in the unit, and the sealed seed. `--clean` skips the camera step and writes 300 dpi PNGs. The first run builds a case-shape reference from the donor writers' alphabet boxes and caches it in `data/index/case_bank.npz`. The Node fixtures are regenerated with `python -m checkgen.amounts --fixture node/test/fixtures/amounts.json` and `python -m checkgen.dates --fixture node/test/fixtures/dates.json`.

## Training

```
export HSA_ENABLE_DXG_DETECTION=1
python -m training.train --model qwen3-vl-2b --passes 2 [--brief 08]       # adapter to models/<brief>/<model>/adapter (default 06)
python -m training.generate --set development --modes ABC                  # whole photo, three steps (own boxes, label boxes)
python -m training.generate --set probes --modes AB
python -m training.evaluate                                                # tables and errors under runs/06/eval/
python -m training.generate --set development --modes D --out runs/07/generate/qwen3-vl-2b/development.jsonl
python -m training.evaluate07                                              # mode D beside A and B, under runs/07/eval/
python -m training.evaluate08                                              # report 07 beside the re-rendered sets, runs/08/eval/
```

- Five tasks, each with its own prompt in `node/prompts.json`: `full` (all twelve fields), `locate` (boxes for the MICR line and the two amounts, in thousandths of the image), and `micr_crop`, `amount_numeric_crop`, `amount_written_crop` (a crop of that field). Each training check gives one example per pass on a seeded task: full 40%, the others 15% each (`training/examples.py`).
- Reading a check takes three steps: the whole photo, then locate, then the three crops, whose readings replace the whole photo's MICR fields and amounts (`training/reading.py`). Where a box or a crop reading is missing, the whole-photo reading stays.
- Crops are cut from the original photo and scaled to about 256 visual tokens, the same rule in training and reading; in training their margins are random, and an amount crop never shows the other amount (`training/crops.py`).
- **Mode D** (brief 07), the fixed three-step reading: when the model's MICR box lies above its amount boxes (on plain paper, when the figures box lies left of the written amount), the photo is turned by 180 degrees and read again from the start; each amount crop is kept clear of the model's box for the other amount with training's shrink rule; and the routing, account and check numbers are kept from both the whole photo and the MICR crop, the crop's served, with whether they agree (`training/reading.py`). `reading.accept` is the first accept decision: routing check digit, the two readings of routing and account agree, the amounts parse and agree, a date, a payee and a signature; plain paper never passes.
- Prompts are read from `node/prompts.json` and the output key order from `node/pipeline.js`, so the model is trained on what the Node layer sends. The crop margins, shrink steps, crop size, upscale limit and token limits live in `node/reading.json`, read by both (brief 10).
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

Brief 08:

```
python -m audit.drawing build|train|tables    # legibility of the generator's own drawing per warp size, and the cleaned-ink ceiling
python -m audit.drawing counts                # how often solid parts and marks are drawn
python -m audit.gate trace --out runs/08/gate/new.pkl    # report 07's error checks re-rendered (--verify: byte-identical to the set)
python -m audit.gate sheets                   # NIST source, old drawing and new drawing side by side, runs/08/gate/
python -m audit.labels training development probes     # a re-render's labels against the old ones (runs/08/old-labels)
python -m audit.sheets --errors runs/08/eval/errors-D.jsonl --generate runs/08/generate/new-adapter/development.jsonl --out runs/08/errors
```

## Data policy

Nothing under `data/`, `models/`, or `runs/` is committed. Licensed handwriting datasets, evaluation sets and their labels, scraped images, and model weights stay on the training machine.

## Run the reader

Two processes: the model server (Python) and the Node.js layer, which turns, crops, applies the rules, runs the deposit gate and serves the deposit page.

```
scripts/demo.sh                      # starts both, waits until both answer, prints the page's address; Ctrl-C stops both
```

or by hand, in two terminals:

```
HSA_ENABLE_DXG_DETECTION=1 python -m serving.server                 # model server on 127.0.0.1:8080
cd node && MODEL_URL=http://127.0.0.1:8080/v1 npm start              # deposit page and API on 127.0.0.1:3000
```

Open `http://127.0.0.1:3000`, take or choose a photo of a check (JPEG or PNG), check the form, and submit. Deposits are written under `data/deposits/` (not committed).

Environment:

| Variable | Default | Meaning |
| --- | --- | --- |
| `CHECK_ADAPTER` | `models/08/qwen3-vl-2b/adapter` | The adapter the model server loads |
| `CHECK_BASE_MODEL` | `qwen3-vl-2b` | Its base model (`training/model.py`) |
| `CHECK_MODEL_PORT` | `8080` | The model server's port, on 127.0.0.1 |
| `MODEL_URL` | `http://127.0.0.1:8080/v1` | Where the Node.js layer finds an OpenAI-compatible server |
| `MODEL` | the server's first model | The model id it asks for |
| `PORT` | `3000` | The Node.js server's port, on 127.0.0.1 |
| `DEPOSITS_DIR` | `data/deposits` | Where deposits are stored |
| `ACCOUNT_LENGTHS` | none | A JSON file mapping a routing number to the account lengths that bank uses, e.g. `{"061000052": [10, 12]}`; a listed bank rejects any other length, in the reader and in the form |
| `READING_MINUTES` | `30` | How long a reading can be submitted after the photo is read |
| `DEMO_LOGS` | `runs/demo` | Where `scripts/demo.sh` writes the two servers' logs |

### The deposit (brief 11)

The customer uploads a photo, the reader fills the form, the customer corrects it, and the gate in `deposit.js` decides on submit. Every rule runs on the server; the page only shows what the server says, and inserts every text as text.

- **The form.** Editable: routing number, account number, check number, amount (dollars and cents), date, payee, memo. Read only: the payer's name and address, the bank's name, the photo with the model's boxes, and the three crops.
- **A field is filled only when the reading stands behind it.** Routing and account: when both readings agree and the number passes the reject rule. Amount: when the figures and the words both parse and agree. The others: what was read (the date only when it is a real date). An empty field always says why, in plain words, with what was read.
- **Errors** block the submit: the reject rule for routing and account numbers (and the bank's own lengths), an amount that is missing, not dollars and cents, or zero, a date that is missing or not real, an empty payee, a check number that is not digits, and a flag not confirmed.
- **Flags** are confirmed one by one and hold the deposit for staff: the amounts were read differently or not both read; no signature; the routing or account readings differ, or no number line was found; the routing number, account number or amount submitted differs from the form's starting value, or was typed into an empty field; the reading was not usable. An edit to the date, payee, memo or check number is recorded, not flagged.
- **A submission ends** refused (HTTP 422, nothing stored), `accepted` (no flag) or `held` (at least one flag).
- **The photo's EXIF orientation is applied first**: a photo with an orientation tag is turned, and the turned pixels are read, stored and shown, as PNG. A photo with no tag goes as it came.

The API:

| Route | Takes | Gives |
| --- | --- | --- |
| `POST /api/read` | the photo as the body (`content-type: image/jpeg`, `image/png` or `image/webp`), or JSON `{"image": "data:image/...;base64,..."}` | `reading_id`, `expires`, `form` (`values`, `empty`: why each empty field is empty, `shown`), `check` (the starting values judged), and `reading` (the reader's full result, below) |
| `GET /api/readings/<id>/photo` | | the photo as read |
| `POST /api/validate` | JSON `{"reading_id", "values": {the seven fields}, "confirmations": [flag codes]}` | `status` (what a submit would give: `refused`, `held` or `accepted`), `errors`, `flags`, `edits`; stores nothing |
| `POST /api/submit` | the same | 422 with the errors, or 201 with `deposit_id`, `status`, `flags`, `edits` |

The server judges a submission against the reading it stored; from the client it takes only the seven values and the confirmations. An unknown or expired reading id is a 404. A reading makes one deposit.

```
curl -s --data-binary @check.jpg -H 'content-type: image/jpeg' http://127.0.0.1:3000/api/read
curl -s -H 'content-type: application/json' http://127.0.0.1:3000/api/submit \
     -d '{"reading_id": "...", "values": {...}, "confirmations": ["amounts_disagree"]}'
```

**The record.** One folder per deposit, `data/deposits/<time>-<random>/`:

| File | Contents |
| --- | --- |
| `photo.jpg` / `photo.png` | The photo as read (PNG when its EXIF orientation was applied) |
| `reading.json` | The reader's result without its crop images |
| `deposit.json` | `status`, `time`, `adapter`, `reading_id`, `submitted` (the seven values) and `normalized` (digits, cents, ISO date), `edits` (field, old, new), `flags` with `confirmed`, `form_start` (the starting values and why each empty field was empty), and the reader's own decision |

and `data/deposits/index.jsonl`, a line per deposit: id, time, status, amount in cents, flag codes, fields edited, adapter. The company replaces this store (`store.js`) with its own.

**The reader's JSON** (`reading` above):

| Key | Contents |
| --- | --- |
| `decision`, `reasons` | `pass`, `review` or `reject`, and the reasons for it, each as a code with a sentence for people. A check is rejected when its served routing or account number cannot be a real one (decision 9 of brief 10: `rejectReasons` in `rules.js`, `reject_reasons` in `training/rules.py`). The deposit gate does not use it; it stays for a caller with no person in the loop |
| `review_reasons` | `training/reading.py`'s `accept`, unchanged ("no MICR line" for its "plain paper") |
| `fields` | The twelve fields as served: strings or null, `signature_present` true or false |
| `amounts` | The two amounts in cents, as the rules parse them (null when one does not parse) |
| `bank` | Both readings of the routing, account and check numbers (`whole`, `crop`, `agree`), `served_from`, and the rule that chose the whole photo's reading when only its routing number passes the check digit (`before_rule`: what would have been served without it) |
| `whole_reading_valid`, `micr_line_found` | Whether the whole-photo reply was a JSON object, and whether locate found the number line |
| `kept` | Fields where the whole photo's reading stayed, and why (no box, crop reply invalid or null) |
| `model`, `orientation` | The model id that answered (the adapter's path), and the EXIF orientation and whether it was applied |
| `turned`, `turn_rule` | Whether the photo was upside down and turned, and which rule decided |
| `boxes`, `boxes_on_photo` | The model's boxes in thousandths, on the photo and on the turned photo; and in pixels of the photo as sent |
| `crops` | For each crop: rectangle, shrink factor, size sent, the model's reply, and the crop itself as a PNG data URL |
| `replies`, `problems` | Every reply as text; replies that were not JSON, cut off or stopped for repeating |
| `timings_ms`, `seconds` | Milliseconds per step, and the whole request in seconds |

`createReader({ modelUrl, accountLengths })` and `readCheck(image, { accountLengths })` take the same optional map of account lengths. The model server speaks `GET /v1/models` and `POST /v1/chat/completions` (images as data URLs), one request at a time, greedy, with the repeat stop of `training/reading.py`. It ignores `response_format`; the Node.js layer checks every answer.

## Node.js layer

```
cd node
npm test                                            # with a fake model server; no GPU
node evaluate.js --set development --save-images    # needs the model server: reads the 180 development checks, runs/10/node/
node deposit-replay.js --today 2026-12-08           # no GPU: recorded readings through the deposit gate, runs/11/replay/
python -m training.parity10 --replay http://127.0.0.1:8080/v1      # against report 08's Python reading, runs/10/parity/
python -m training.geometry_fixture                 # rewrites node/test/fixtures/geometry.json after a geometry change
```

Node.js 20.9 or later (v26.14.0 here, under `~/.local`); the one dependency is `sharp`, for decoding, turning, cutting and scaling.
