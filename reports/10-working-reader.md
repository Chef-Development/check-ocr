# Report 10: the working reader

All numbers come from the development set. **They are development results, not test results.** Only the development set and its manifest were read. Nothing was trained and no set was rendered. The adapter is brief 08's, `models/08/qwen3-vl-2b/adapter`, unchanged.

## Result

- **The reader works end to end.** A photo goes into the Node.js layer, and the twelve fields come out with a decision: pass, review or reject. The layer reads the photo in report 07's mode D: whole photo, locate, turn an upside-down photo and start again, the three crops, and two readings of the bank numbers. A Python model server answers over the OpenAI chat-completions API. `scripts/demo.sh` starts both, and the page shows the decision first.
- **Node.js gives Python's answers.** On the 180 development checks, served fields and the accept decision match on 172. The other 8 are explained one by one below:

  | Cause | Checks |
  |---|---|
  | One request at a time instead of Python's batches of 8 (the model, not the code) | 6 |
  | The pixels: sharp's crop against PIL's | 1 |
  | Decision 5, the new bank-number rule | 1 |
  | A bug in the Node.js port | **0** |

  - **No difference comes from the Node.js code.** On every check where the two runs received the same input, the Node.js code's own steps (geometry, rules, decision) gave the same results as Python's.
  - The Node.js scoring port agrees with `training/scoring.py` on every measure of every check.
- **The measures, beside report 08's Python numbers for the same adapter in mode D** (165 standard checks):

  | | Python (report 08) | **Node.js** |
  |---|---|---|
  | Primary: routing, account and amount | 160 | **162** |
  | Routing / account / check number | 162 / 163 / 164 | 164 / 164 / 164 |
  | Amount / figures / words | 163 / 159 / 163 | 163 / 159 / 163 |
  | Date / payee | 151 / 157 | 152 / 157 |
  | Pass the accept decision | 134, all correct | **135, all correct** |

  - Of the two extra primary checks, decision 5 gives one (0051-01).
  - The pixel difference gives the other (0035-02). There, sharp's crop happened to read a blurred digit right where PIL's crop did not.
  - The two runs read plain paper the same: 14 of 15.
- **Three outcomes (decision 9, added to the brief on `main` during this session).** On development:

  | | Pass | Review | Reject |
  |---|---|---|---|
  | Standard checks (165), Node.js | 135 | 29 | **1** |
  | Plain-paper checks (15), Node.js | 0 | 0 | **15** |
  | Standard checks, Python's readings under the same rule | 134 | 28 | 3 |

  - **The one rejected standard check is 0040-00.** Its blurred MICR line was read out of order: a 6-digit routing number, and the check number as the account. Its routing and account numbers were both wrong.
  - **Every plain-paper check is rejected.** None has a routing number, and a missing routing number is one of the rule's reasons (see question 1).
  - **No check whose bank numbers are right is rejected.**
- **Decision 5 fired on 2 checks.** It changed the served bank numbers on one, 0051-01: from the crop's wrong routing and account numbers to the whole photo's right ones. Both checks still go to review, as the rule requires.
- **Speed: 10.2 s per check, one request at a time.** Python's batches of 8 took 3.8 s on a shared card, and 2.3 s alone in report 08.
  - The whole-photo reading alone takes 5.0 s.
  - Everything Node.js does itself takes 0.04 s per check: decoding, turning, cutting, scaling and PNG encoding.
  - Batching was left out of this brief (decision 9).
- **Node.js v26.14.0 (LTS)** is installed under `~/.local`, checked against nodejs.org's SHA-256. `sharp` 0.35.6 is the one dependency.
- **Tests:**
  - `npm test`: 47 tests, all pass, with a fake model server.
  - `python -m unittest`: 242 tests, **OK** (226 from earlier briefs, 16 new).
  - The reject rule runs on the same 32 cases on both sides.
- **GPU:** nothing else was using the card. Before loading, torch saw 15.58 of 16.98 GB free; the Windows desktop holds the rest.

## What was built

### The model server: `serving/server.py`

`python -m serving.server` loads the base model and the adapter once and serves on 127.0.0.1:8080.

- **What it uses:** only the standard library's `HTTPServer` (not the threading one, so one request at a time), `training/model.py`, and `training/generate.py`'s repeat stop. No new Python package.
- **Routes:** `GET /v1/models` and `POST /v1/chat/completions`, with images as base64 data URLs.
- **The prompt:** the request's parts keep their order. An image followed by a prompt gives exactly the chat turn the model was trained on (`training/examples.py`); a test holds it to that.
- **Generation:** greedy. `max_tokens` (or `max_completion_tokens`) is honoured, default 512, at most 2048. The repeat stop of `training/reading.py` is always on.
  - A reply cut off at its limit ends with `finish_reason: "length"`.
  - A reply stopped for repeating ends with `"stop"` and `repeated: true`.
- **`response_format` is accepted and ignored.**
- **Refusals (400, with a reason):**
  - no image;
  - more than one image;
  - a URL that is not a data URL;
  - base64 that does not decode;
  - bytes that are not an image;
  - an unknown or missing model;
  - `stream`, `n` above 1, or a bad `max_tokens`.
- **Other errors:** 404 for other routes, 413 above 32 MB, and 500 with the reason if generation fails. The server keeps serving after any of them.
- **Environment:**
  - `CHECK_ADAPTER` sets the adapter (default `models/08/qwen3-vl-2b/adapter`), so a later adapter drops in.
  - `CHECK_BASE_MODEL` and `CHECK_MODEL_PORT` set the base model and the port.
  - The model id is the adapter's path relative to the repo, so a client sees which adapter answers.
- **Tests:** `tests/test_server.py`, 11 tests, run the request handling against a stub in place of the model.

### The Node.js layer: `node/`

| File | What it does |
|---|---|
| `pipeline.js` | `readCheck(image)`: decision 4, step for step. Merges the crop readings into the whole photo's (as `reading.merge`), applies decision 5 and calls the decision. Returns the twelve served fields, both amounts in cents, both readings of the bank numbers and where the served ones came from, the boxes, whether the photo was turned and by which rule, the three crops, every reply, problems, and milliseconds per step. |
| `geometry.js` | Port of `crops.py` and `reading.py`'s geometry: box parsing, the upside-down rule, reading rectangles with the shrink rule, the separating-axes overlap test, the cut, the scale, the turned box. It includes Python's `round()` (halves to even). |
| `images.js` | sharp: decoding to RGB, turning by 180 degrees, cutting and scaling, PNG. See [Scaling](#scaling-sharp-against-pil). |
| `rules.js` | Strict parsing unchanged. New: `bankReadings` (the two readings), `bankSource` (decision 5), `accept` (`reading.accept`, line for line), `rejectReasons` and `outcome` (decision 9), and each reason in plain words. The old `review()` is gone: decisions 6 and 9 replace it. `training/rules.py` has the Python port of the reject rule. |
| `scoring.js` | Port of `training/scoring.py`'s `score_full`. |
| `evaluate.js` | `node node/evaluate.js --set development`: refuses any other set, checks every check against the manifest, reads one check at a time and scores it. |
| `server.js` | `GET /` serves the page. `POST /api/read` takes the photo as the raw body or as JSON with a data URL. |
| `public/index.html` | The page, no framework. In order: the decision and its reasons in plain words (a rejection in red with a border and "not sent to a person", a review in amber), the twelve fields, the two amounts side by side with their parsed values, both readings of the bank numbers with which one was served, and the three crops the model read with its replies. Then the photo with the model's boxes drawn on it, and the time per step. |
| `reading.json` | Decision 7. Crop margins, shrink steps, crop size in tokens, token side, upscale limit, smallest crop side, and the five token limits. `training/crops.py` and `training/reading.py` now read them from here; the values are unchanged, and a test pins them. |

**What goes to the server.**

- The photo goes as it came: the bytes, as a data URL of their own type.
- The turned photo and the crops go as PNG.
- Each request carries the task's prompt from `prompts.json`, its token limit from `reading.json` and `temperature: 0`.
- Each request also carries a JSON schema for its task in `response_format`. Our server ignores it; a server that honours it may use it.
- Every reply is checked:
  - a reply that is not one JSON object counts as invalid, as in Python;
  - a field of the wrong type is served as null and named in `problems`. The decision reads it the same either way.

**"No MICR line".** Python's `accept` took "plain paper" from the label, and Node.js has no label. It takes "no MICR line" from the model: the locate step, on the upright photo, found no MICR box.

- On development the two agree exactly: all 15 plain-paper checks, and none of the 165 standard ones.
- Without that reason, none of the 15 would pass anyway: none has a routing number, so they also fail the routing check and the two readings.

**Decision 5, as written.**

- **When it fires:** the two routing readings differ and exactly one passes its check digit.
- **What is served:** that reading's routing, account and check numbers, as that reading gives them. A null in it is served as null, even where the merge would have filled it from the other reading.
- **What stays the same:** the check still goes to review, because the readings differ.
- **Where it shows:** `bank.served_from` and `bank.rule` say when the rule applied. `bank.before_rule` keeps what would have been served without it.

### Geometry matches Python exactly

`python -m training.geometry_fixture` writes `node/test/fixtures/geometry.json`, seeded, with 444 cases:

- **400 random cases:** image sizes from 64 × 48 to 4,200 × 3,200. Each has three model boxes. About a quarter of the raw answers are malformed: floats, three values, reversed corners, booleans, strings, or beyond 1,000. In 60% of cases the written amount is placed just beside the figures, so the shrink rule is exercised.
- **4 hand-made edge cases.**
- **40 cases found by search,** whose crop rectangles have half-pixel edges (97 edges in all, where Python's `round` goes to the even number).

For every case Python records:

- the parsed boxes;
- whether the photo is upside down, and by which rule;
- each crop's pixel box, rectangle and shrink factor;
- the whole-pixel cut, the scale and the scaled size;
- the turned box.

The fixture holds 1,097 crops: 309 shrunk, 140 where even the bare box reaches the other amount, 12 too small to cut, and both directions of scaling, up to the 4× limit. `node/test/geometry.test.js` reproduces every number with strict equality. A Python test fails if the fixture no longer matches what Python computes.

### Tests with a fake model server

`node/test/pipeline.test.js`, `server.test.js`, `rules.test.js`, `images.test.js` and `geometry.test.js`: 47 tests. With a fake OpenAI-compatible server that answers by task:

- an upright photo: five requests, a pass, the served fields;
- each request carries its prompt, token limit and schema; the photo goes as it came, the crops as PNG;
- a crop is cut where the box says, at Python's size;
- **an upside-down photo is turned once and read again from the start:** seven requests. The second whole-photo request carries the photo turned, as PNG, with the red corner now bottom right. The turned photo's reading is served, and the crops are cut from it;
- a photo still upside down after turning is not turned again;
- **a missing box falls back to the whole-photo reading** ("no box"), and that crop is not requested;
- an invalid or null crop reply keeps the whole-photo reading;
- **a whole-photo reply that is not valid JSON goes to review and does not crash.** All twelve fields are served null, with Python's seven reasons;
- a locate reply that is not JSON: no crops, and review with "no MICR line";
- values of the wrong type are served as null;
- **each rule of the decision on its own:** no MICR line, routing check, routing readings differ, account readings differ, the check number not compared, an amount that does not parse, amounts that disagree, an impossible date, a date past next year, a blank payee, no signature, wrong types, no reply at all;
- **decision 9 through the pipeline:**
  - a routing number failing its check digit is rejected, with its reason in words;
  - a 4-digit account number is rejected;
  - readings that only differ are reviewed;
  - no number line is rejected;
  - the bank account lengths a caller passes reject other lengths;
- **decision 9 on its own:** 32 cases in `node/test/fixtures/reject.json`, run by both `rules.test.js` and `tests/test_working_reader.py`. They cover:
  - every routing reason: missing, blank, a number instead of text, 8 or 10 digits, a space, a letter, all zeros, prefixes 13 and 50, prefix 80 allowed, a failed check digit;
  - every account reason: missing, blank, 4 / 5 / 17 / 18 digits, spaces and dashes between digits, separators counted for nothing, a letter, a MICR symbol, a leading or trailing dash, surrounding spaces;
  - both numbers wrong at once;
  - the per-bank lengths: a length that fits, one that does not, another bank's lengths, separators dropped first;
- **decision 5 in each of its cases:**
  - only the whole photo passes (its three numbers are served, and the check still goes to review);
  - only the crop passes;
  - both pass;
  - neither passes;
  - no crop reading;
  - readings that agree;
  - a number in place of a string;
- images:
  - an enlarged crop of one colour stays that colour to its edges;
  - a reduced crop has the planned size;
  - two turns give the photo back;
- the server:
  - the raw body and JSON;
  - a GIF, non-JSON and an oversized body are refused before the model is asked;
  - a model server error is a 502;
  - a hung model server times out.

## Node.js

- **Version:** the current LTS on nodejs.org's release index on 7 December 2026 was **v26.14.0 ("Lithium", released 30 November 2026)**.
- **Download:** `node-v26.14.0-linux-x64.tar.xz` and `SHASUMS256.txt` from `https://nodejs.org/dist/v26.14.0/`.
- **Check:** `sha256sum -c` against the tarball's line, `9d71dc17…b0e8f1`: **OK**. The SHASUMS file's own GPG signature was not checked.
- **Unpacked** to `~/.local/lib/nodejs/node-v26.14.0-linux-x64/`, with `node`, `npm` (11.21.3) and `npx` linked into `~/.local/bin`, which is on `PATH`. No sudo, no version manager, no global packages.
- **Dependency:** `npm install --save sharp` in `node/` installed `sharp` 0.35.6, which bundles libvips 8.18.8 with mozjpeg. `package-lock.json` is committed; `node_modules/` is not.
  - The permission classifier first blocked that install. You allowed it, and it ran unchanged.
  - `engines` is now `>=20.9`, sharp's own minimum.

## Does Node.js give the same answers?

### How it was measured

**The Node.js run.**

- Started the model server (`python -m serving.server`, adapter 08).
- Ran `node node/evaluate.js --set development --save-images`: 180 checks, one request at a time, 1,833 s in all.
- Every crop sent was saved, along with a hash of each decoded photo.

**The comparison.**

- `python -m training.parity10 --replay http://127.0.0.1:8080/v1` compares the run with report 08's Python reading: `runs/08/generate/new-adapter/development.jsonl`, scored as `evaluate07.score_mode(..., "D")`.
- For every served field that differs, it finds the step that produced it: the whole photo, or the crop of that field.
- It asks the running server again with Python's own input for that step:
  - for a whole-photo reply, the photo itself (identical bytes in both runs);
  - for a crop, PIL's crop cut from Python's exact rectangle.
- If the server answers Python's input as it answered Node.js, the difference is the batching. If it answers as Python did, the difference is the pixels.

**One difference in method:** Python generated in batches of 8 with left padding; the server answers one request at a time.

### Development, standard checks (165)

| Measure | Python (report 08) | Node.js |
|---|---|---|
| **Primary: routing, account and amount** | 97.0% (160/165) | **98.2% (162/165)** |
| Routing number | 98.2% (162/165) | 99.4% (164/165) |
| Account number | 98.8% (163/165) | 99.4% (164/165) |
| Check number | 99.4% (164/165) | 99.4% (164/165) |
| Amount (words, else figures) | 98.8% (163/165) | 98.8% (163/165) |
| Figures, by value | 96.4% (159/165) | 96.4% (159/165) |
| Words, by value | 98.8% (163/165) | 98.8% (163/165) |
| Date, by value | 91.5% (151/165) | 92.1% (152/165) |
| Payee (folded) | 95.2% (157/165) | 95.2% (157/165) |
| Invalid output | 0 | 0 |

### Development, plain-paper checks (15)

| Measure | Python (report 08) | Node.js |
|---|---|---|
| **Primary** | 93.3% (14/15) | 93.3% (14/15) |
| Routing / account / check number | 15 / 15 / 15 | 15 / 15 / 15 |
| Amount (words, else figures) | 93.3% (14/15) | 93.3% (14/15) |
| Figures, by value | 100.0% (15/15) | 100.0% (15/15) |
| Words, by value | 93.3% (14/15) | 93.3% (14/15) |
| Date, by value | 80.0% (12/15) | 80.0% (12/15) |
| Payee (folded) | 93.3% (14/15) | 93.3% (14/15) |
| Invalid output | 0 | 0 |

On plain paper, "right" for the bank numbers means null, as on the label.

### The accept decision

| Standard checks (165) | Python | Node.js |
|---|---|---|
| Pass | 134 | **135** |
| Pass, routing, account and amount all right | 134 | 135 |
| Pass with the routing number wrong | 0 | 0 |
| Pass with the account number wrong | 0 | 0 |
| Pass with the amount wrong | 0 | 0 |
| Plain-paper checks that pass (of 15) | 0 | 0 |

**Reasons for review** (standard checks; a check can have several):

| Reason | Python | Node.js |
|---|---|---|
| Amounts disagree | 16 | 16 |
| Signature | 6 | 6 |
| Date | 6 | 5 |
| Routing check | 3 | 1 |
| Routing readings differ | 3 | 3 |
| Account readings differ | 2 | 2 |
| Payee | 2 | 2 |
| Amount does not parse | 1 | 1 |

On plain paper, all 15 go to review in both runs. Python gives "plain paper" and Node.js "no MICR line", each on all 15.

### Every check where Node.js and Python differ

Served fields or the decision differ on 8 of 180 checks. The reasons differ only where a field differs.

| Check | Field | Label | Python | Node.js | Decision (Python → Node.js) | Cause |
|---|---|---|---|---|---|---|
| 0001-00 | memo | surface | state | **surface** | pass → pass | batching, whole photo |
| 0015-00 | figures | 90.17 | 30.17 | 10.17 | review → review | batching: the figures box moved by 1 thousandth (1.07 pixels), so a slightly different crop was cut |
| 0024-01 (plain) | memo | paper | passage | power | review → review | batching, whole photo |
| 0034-01 | date | 4/11/2026 | 4/1/12026 | **4/11/2026** | review → **pass** | batching, whole photo |
| 0035-00 | payee | kim duncan | Kim Duncan | **kim duncan** | pass → pass | batching, whole photo (folded, both are right) |
| 0035-02 | routing | 326289262 | 376289262 | **326289262** | review → review | **pixels**: the server answers PIL's crop with Python's 376…, and sharp's with the right number |
| 0040-00 | routing, check number | 288777841, 7411 | 2285964, 62877841 | 285964, 677847 | review → review | batching, MICR crop (same rectangle; the server answers PIL's crop as it answered sharp's) |
| 0051-01 | routing, account | 061893201, 1837812281 | 061893204, 4837812281 | **061893201, 1837812281** | review → review | decision 5 |

- **Batching (6 checks).** For each, the server was given Python's own input again, one request at a time. It answered exactly as it had answered Node.js, never as Python's batch did.
  - For the four whole-photo readings, the input is byte for byte the same photo in both runs.
  - The difference is numerical: a batch of 8 with left padding runs different bf16 kernels from a batch of one, and a close token choice can flip. The flips are mixed:
    - 3 got better (0001-00, 0034-01, 0035-00);
    - 1 is wrong both ways (0024-01's memo);
    - 2 change one wrong value for another (0015-00, 0040-00, both on blurred or ambiguous digits that report 08 already counted as errors).
- **The pixels (1 check).** 0035-02 is one of report 08's three blurred MICR lines (motion blur 5.4 pixels).
  - Node.js and Python cut the same rectangle.
  - The 2 differs by a few levels between sharp's and PIL's scaling, and the model's reading of it flips between 2 and 7.
  - The crop is now right, so Node.js reads this check's routing number right where Python did not. It goes to review all the same, because the whole photo's reading (326209262) differs.
  - This is one reading out of 524 crops.
- **Decision 5 (1 check):** see below.

**Replies, step by step** (the same text from both runs):

| Step | Same |
|---|---|
| Whole photo | 174 of 180 |
| Locate | 28 of 180 |
| Whole photo, turned | 7 of 7 |
| Locate, turned | 5 of 7 |
| MICR crop | 163 of 165 |
| Figures crop | 179 of 180 |
| Words crop | 179 of 179 |

- **Locate replies almost never match as text, but the boxes barely move.** Over the 524 boxes found in both runs, the largest coordinate difference is 0 thousandths on 286, 1 on 236 and 2 on 2.
- **Crops:**
  - 286 crops are cut from exactly the same rectangle; 284 of them got the same reply.
  - 238 crops are cut from a rectangle moved by a pixel or so; 237 of them still got the same reply.
- **Both runs turned the same 7 photos.**

### Scaling, sharp against PIL

**Decoding is identical.** All 180 photos decode to the same RGB pixels in sharp (libvips with mozjpeg) as in PIL (SHA-256 of the pixels). Turning by 180 degrees reorders pixels exactly. So the whole photo, and the turned photo sent as PNG, reach the model exactly as in Python.

**Scaling is close, not identical.**

- **Reducing:** sharp's `resize` with the cubic kernel is PIL's bicubic filter (Catmull-Rom).
- **Enlarging:** sharp's `resize` ignores the kernel. Every kernel gave the same pixels, and they were offset from PIL's pixel centres. On the first development crops that left a mean difference of 2.40 levels, up to 85.
- **The fix:** `images.js` enlarges with sharp's `affine` instead, with libvips' bicubic (also Catmull-Rom) about pixel centres, on the region padded with copies of its edge pixels. Without the padding, affine reads black past the edge. Still sharp, as decision 8 says, but sampling as PIL does.
- **The result,** over all 524 crops of the run, against PIL's crop of the same rectangle:

  | | sharp `resize` (first trial, 9 crops) | **as built (524 crops)** |
  |---|---|---|
  | Mean difference, levels of 255 | 2.40 | **0.055** |
  | Largest difference | 85 | **8** |
  | Values that differ | 64.9% | 5.4% |
  | Values that differ by more than 2 | 21.2% | 0.007% |

  - **What is left:** fixed-point rounding inside libvips, and the edge, where PIL renormalises its filter and sharp copies the edge pixel.
  - Reducing does not occur on development: every crop there is enlarged. On sample regions cut from development photos at scales 0.45 to 0.86, sharp's `resize` differs from PIL by a mean 0.10 levels, at most 7.
- **Effect on the readings:** 1 reply in 524 crops changed (0035-02 above).

### What decision 5 changed

It fired on 2 of 180 checks:

| Check | Fired because | Served before | Served after | Label | Decision |
|---|---|---|---|---|---|
| 0035-02 | the crop's routing (326289262) passes its check digit and the whole photo's (326209262) does not | 326289262 / 578469277 / 218 (the crop's) | the same | 326289262 / 578469277 / 218 | review: routing readings differ |
| **0051-01** | the whole photo's routing (061893201) passes and the crop's (061893204) does not | 061893204 / **4837812281** / 5834 (the crop's) | **061893201 / 1837812281 / 5834** (the whole photo's) | 061893201 / 1837812281 / 5834 | review: routing and account readings differ, no date |

- **0035-02:** the rule serves the crop, which mode D served already, so nothing changes.
- **0051-01:** the rule turns two wrong bank numbers into two right ones. It is the blurred photo of report 08's question 2 (motion blur 5.4 pixels). Its review reasons lose "routing check".
- **Report 08's other blurred checks:** on 0040-00 neither routing reading passes, so the rule does not fire. On 0035-02, Python's run had neither passing; one-at-a-time reading made the crop right (see above).
- **No check that passes is touched,** since the rule fires only when the readings differ.

### Three outcomes (decision 9)

**The rule.** Decision 9 was added to the brief on `main` while this session ran (commit `32ac882`), and is built as written:

- a check is **rejected**, with no person, when its routing or account number as served cannot be a real one:
  - **routing:** missing, not nine digits, all zeros, an unassigned prefix, or a failed check digit;
  - **account:** missing, anything but digits once spaces and dashes between digits are dropped, or fewer than 5 or more than 17 digits;
- the caller may pass `accountLengths`, a map from a routing number to the account lengths that bank uses; a listed bank rejects any other length. It is empty by default;
- everything else that fails accept is **review**, and **pass** is unchanged;
- a rejection's reasons are the reject rule's, in words; `review_reasons` keeps accept's.

**One reading of the rule.** Part 2 requires that a whole-photo reply that is not valid JSON goes to review. Such a reply serves no routing number, which the rule alone would reject. A garbled reply says nothing about the check, so it goes to review: the reject rule applies only when the whole-photo reading was valid JSON.

**Outcomes on development.** These come from the served fields of the 180-check run. The Node.js and Python ports give the same outcome and reasons on all 180, and the four photos sent to the live server (below) came back the same.

| | Pass | Review | Reject |
|---|---|---|---|
| **Node.js, standard (165)** | **135** | **29** | **1** |
| **Node.js, plain paper (15)** | 0 | 0 | **15** |
| Python's readings, standard | 134 | 28 | 3 |
| Python's readings, plain paper | 0 | 0 | 15 |

**Rejected, check by check:**

| Check | Routing served | Account served | Reasons | Label |
|---|---|---|---|---|
| 0040-00 | 285964 | 7411 | routing number not nine digits; account number too short | 288777841 / 12285964 |
| 15 plain-paper checks | none | none | routing number missing; account number missing | none |

- **0040-00 is right to reject.** The MICR crop of a blurred photo read the account number as the routing number (and dropped two digits), and the check number as the account. Both served numbers are wrong.
- **Python's readings would add two rejects,** both on blurred MICR lines:
  - **0035-02**, routing 376289262: prefix 37 is not assigned. In Node.js the crop read it right.
  - **0051-01**, routing 061893204: a failed check digit. In Node.js decision 5 served the whole photo's right numbers.
  - On these two checks, rejecting would have thrown away checks whose numbers one of the two readings had right.
- **No standard check with right bank numbers is rejected.**
- **The plain-paper checks** have no MICR line, so no routing or account number is ever served, and the rule rejects all 15 (question 1).

### Seconds per check

Node.js, one request at a time, means over all 180 checks (`performance.now`, milliseconds per step from `timings_ms`):

| Step | Node.js, one at a time | Python, batches of 8 (report 08) |
|---|---|---|
| Decode the photo (sharp) | 0.006 | |
| Whole photo | **4.953** | 1.639 |
| Locate | **2.518** | 0.992 |
| Turn the photo, PNG (7 checks) | 0.001 | |
| Whole photo, turned (7 checks) | 0.187 | 0.218 |
| Locate, turned (7 checks) | 0.095 | 0.121 |
| Cut and scale the three crops, PNG | 0.030 | |
| MICR crop | 1.260 | 0.393 |
| Figures crop | 0.474 | 0.200 |
| Words crop | 0.643 | 0.253 |
| **Total** | **10.17** | **3.82** |

- **Spread:** median 10.09 s, 90th percentile 11.02 s, fastest 5.89 s, slowest 19.08 s. A turned photo takes 16.9 s on average, since it is read twice.
- **Node.js's own work** (decode, turn, cut, scale, PNG) is 0.04 s, 0.4% of the total. The rest is the model, and three quarters of that is the whole photo and locate.
- **The Python column** is report 08's run, which shared the card with another project's job and ran about 1.6 times slower than alone. The same reading by the brief 06 adapter took 2.33 s per check alone, so one request at a time is about 4 times slower than batches of 8 alone.
- **Clocks under WSL disagree.** In the demo, one request measured 10.7 s inside Node.js, 9.8 s by curl and 7.9 s by `time`. The 180-check means use one monotonic clock throughout, and they add up to the run's 1,833 s; single requests may be off by a second or two.

## Running it

**What `scripts/demo.sh` does.**

- Starts `python -m serving.server` (with `HSA_ENABLE_DXG_DETECTION=1`) and `node server.js` from `node/`, with logs under `runs/10/demo/`.
- Refuses to start if a port is already taken.
- Waits until the page and `GET /v1/models` both answer, then prints the address.
- Ctrl-C, or either server exiting, stops both.
- **Tried:**
  - ready in about 15 s, since the model loads in 8 to 15 s;
  - Ctrl-C printed `stopped`, the script exited with 130, and neither process was left.

**The README** has a new section, "Run the reader": the two commands, the six environment variables, and what the JSON holds.

**Development photos sent to the page's endpoint.** The first three were sent before decision 9 was built and sent again after; their outcomes did not change.

| Photo | Decision | Turned | Seconds (in Node.js) |
|---|---|---|---|
| development-0001-01 | pass | no | 12.1 (first request after start) |
| development-0009-02 | pass | **yes** | 19.1 |
| development-0051-01 | review: routing and account readings differ, date | no | 9.9 |
| development-0040-00 (after decision 9 was added) | **reject**: routing number not nine digits, account number too short | no | 10.3 |

**One request and its JSON.**

```
curl -s --data-binary @data/sets/development/development-0051-01.jpg \
     -H 'content-type: image/jpeg' http://127.0.0.1:3000/api/read
```

The three crop images are shortened here; each is a complete PNG data URL in the reply.

```json
{
 "decision": "review",
 "reasons": [
  {
   "code": "routing_number readings differ",
   "text": "The two readings of the routing number (whole photo and close-up) differ."
  },
  {
   "code": "account_number readings differ",
   "text": "The two readings of the account number (whole photo and close-up) differ."
  },
  {
   "code": "date",
   "text": "The date is missing or is not a real date."
  }
 ],
 "review_reasons": [
  {
   "code": "routing_number readings differ",
   "text": "The two readings of the routing number (whole photo and close-up) differ."
  },
  {
   "code": "account_number readings differ",
   "text": "The two readings of the account number (whole photo and close-up) differ."
  },
  {
   "code": "date",
   "text": "The date is missing or is not a real date."
  }
 ],
 "fields": {
  "routing_number": "061893201",
  "account_number": "1837812281",
  "check_number": "5834",
  "amount_numeric": "360.00",
  "amount_written": "THREE HUNDRED SIXTY AND XX/100",
  "date": null,
  "payee": "jennifer maxwell",
  "payer_name": "Michael R. Weaver",
  "payer_address": "9281 Eagle Drive Apt 36A\nMarshall, KY 17480",
  "bank_name": "Oakenhollow Bank and Trust",
  "memo": "membership",
  "signature_present": true
 },
 "amounts": {
  "figures_cents": 36000,
  "words_cents": 36000
 },
 "bank": {
  "routing_number": {
   "whole": "061893201",
   "crop": "061893204",
   "agree": false
  },
  "account_number": {
   "whole": "1837812281",
   "crop": "4837812281",
   "agree": false
  },
  "check_number": {
   "whole": "5834",
   "crop": "5834",
   "agree": true
  },
  "served_from": "whole",
  "rule": "the routing readings differ and only the whole-photo reading passes its check digit",
  "before_rule": {
   "routing_number": "061893204",
   "account_number": "4837812281",
   "check_number": "5834"
  }
 },
 "whole_reading_valid": true,
 "kept": {},
 "turned": false,
 "turn_rule": "micr",
 "image_size": [
  1420,
  1065
 ],
 "boxes": {
  "photo": {
   "micr_line": [
    253,
    645,
    671,
    702
   ],
   "amount_numeric": [
    709,
    448,
    797,
    475
   ],
   "amount_written": [
    262,
    501,
    691,
    543
   ]
  }
 },
 "boxes_on_photo": {
  "micr_line": [
   359.3,
   686.9,
   952.8,
   747.6
  ],
  "amount_numeric": [
   1006.8,
   477.1,
   1131.7,
   505.9
  ],
  "amount_written": [
   372.0,
   533.6,
   981.2,
   578.3
  ]
 },
 "locate_valid": true,
 "crops": {
  "micr_crop": {
   "rect": [
    325.87,
    665.68,
    986.21,
    768.88
   ],
   "shrink": 1,
   "size": [
    1296,
    202
   ],
   "image": "data:image/png;base64,iVBORw0KGgoAAAANSU...",
   "reply": "{\"routing_number\": \"061893204\", \"account_number\": \"4837812281\", \"check_number\": \"5834\"}"
  },
  "amount_numeric_crop": {
   "rect": [
    990.96,
    467.06,
    1147.56,
    515.94
   ],
   "shrink": 1,
   "size": [
    628,
    196
   ],
   "image": "data:image/png;base64,iVBORw0KGgoAAAANSU...",
   "reply": "{\"amount_numeric\": \"360.00\"}"
  },
  "amount_written_crop": {
   "rect": [
    347.44,
    517.91,
    1005.82,
    593.95
   ],
   "shrink": 1,
   "size": [
    1508,
    174
   ],
   "image": "data:image/png;base64,iVBORw0KGgoAAAANSU...",
   "reply": "{\"amount_written\": \"THREE HUNDRED SIXTY AND XX/100\"}"
  }
 },
 "replies": {
  "full": "{\"routing_number\": \"061893201\", \"account_number\": \"1837812281\", \"check_number\": \"5834\", \"amount_numeric\": \"360.00\", \"amount_written\": \"THREE HUNDRED SIXTY AND XX/100\", \"date\": null, \"payee\": \"jennifer maxwell\", \"payer_name\": \"Michael R. Weaver\", \"payer_address\": \"9281 Eagle Drive Apt 36A\\nMarshall, KY 17480\", \"bank_name\": \"Oakenhollow Bank and Trust\", \"memo\": \"membership\", \"signature_present\": true}",
  "locate": "{\"micr_line\": [253, 645, 671, 702], \"amount_numeric\": [709, 448, 797, 475], \"amount_written\": [262, 501, 691, 543]}",
  "micr_crop": "{\"routing_number\": \"061893204\", \"account_number\": \"4837812281\", \"check_number\": \"5834\"}",
  "amount_numeric_crop": "{\"amount_numeric\": \"360.00\"}",
  "amount_written_crop": "{\"amount_written\": \"THREE HUNDRED SIXTY AND XX/100\"}"
 },
 "problems": [],
 "timings_ms": {
  "decode": 5.6,
  "full": 4770.5,
  "locate": 2596.5,
  "cut": 29.8,
  "micr_crop": 1298.4,
  "amount_numeric_crop": 424.4,
  "amount_written_crop": 664.1,
  "total": 9791.3
 },
 "seconds": 9.791
}
```

This is the decision-5 check. The crop misread the blurred routing and account numbers, and the whole photo's reading, which passes the check digit, is served. It goes to review because the two readings differ and because the model read no date.

## Notes and deviations

- **Enlarging uses sharp's `affine`, not `resize`.** Both are sharp. `resize` sampled off PIL's pixel centres when enlarging, which every development crop is. See [Scaling](#scaling-sharp-against-pil).
- **"No MICR line" comes from the model's locate box,** not from a label. It matched the label on all 180 development checks.
- **A whole-photo reply that is not JSON is reviewed, never rejected,** as Part 2 requires; decision 9 applies only to a valid reading. See [Three outcomes](#three-outcomes-decision-9).
- **Decision 9 arrived mid-session.** The brief on `main` gained it (commit `32ac882`) after this session had started from the earlier text. It is built, tested on both sides, and measured on development from the served readings of the 180-check run. Since the rule depends on nothing but served fields, the run was not repeated.
- **What decision 5 serves.** It serves the chosen reading's three numbers as that reading gives them, nulls included.
- **Per-task schemas.** Node.js sends a JSON schema for each task in `response_format`; our server ignores it.
- **What the decoding does not do,** as training did not:
  - EXIF orientation is not applied;
  - embedded colour profiles are not converted;
  - alpha is dropped.
  The page shows the photo the same way (`image-orientation: none`), so its boxes line up.
- **What is not in this brief:** input checks, batching, confidence and the date window (decision 9).
- **Report 08's Python numbers cannot be reproduced one request at a time:** 6 checks read differently in batches of 8. From now on, measuring through the server measures what is served.

## Questions for the project owner

1. **Should a check with no MICR line be rejected, or reviewed?** Decision 9 rejects a missing routing number, so every plain-paper check is rejected with no person: all 15 on development. Decision 6 already kept them from passing, but sent them to a person. If plain-paper checks should still reach a person, "routing number missing" and "account number missing" could stay review when the locate step found no MICR line, and reject only a number that was read but cannot be real.
2. **Phone photos carry an EXIF orientation.** A photo held sideways is stored sideways with a tag that says so. Training never applied the tag, and neither does the reader, so the model sees such a photo sideways, which mode D cannot turn. Should the Node.js layer apply the EXIF orientation before reading? Or should it refuse such photos, with the input checks that come with the calibration set? It changes nothing on development, where no photo has the tag.

## Files

- **Model server:** `serving/server.py`, `serving/__init__.py`.
- **Node.js:**
  - new: `node/geometry.js`, `node/images.js`, `node/scoring.js`, `node/evaluate.js`, `node/reading.json`, `node/package-lock.json`;
  - rewritten: `node/pipeline.js`, `node/server.js`, `node/public/index.html`;
  - changed: `node/rules.js` (`accept`, `bankReadings`, `bankSource`, reasons; `review` removed), `node/package.json` (`sharp`, `engines`).
- **Node.js tests:** `node/test/pipeline.test.js`, `geometry.test.js`, `images.test.js`, `fake-model.js`, `fixtures/geometry.json`, `fixtures/reject.json` (shared with Python); `rules.test.js` and `server.test.js` updated.
- **Python:**
  - new: `training/geometry_fixture.py` (writes the fixture), `training/parity10.py` (the comparison);
  - changed: `training/crops.py` and `training/reading.py` (read `node/reading.json`), `training/rules.py` (the reject rule's port).
- **Python tests:** `tests/test_server.py`, `tests/test_working_reader.py`.
- **Demo:** `scripts/demo.sh`.
- `README.md`, and this report.
- **Not committed, under `runs/10/`:**
  - `node/` (the 180 readings, their summary and the 524 crops);
  - `parity/` (`results.json`, `tables.md`);
  - `demo/` (logs, the three replies);
  - `trial/`;
  - logs.
