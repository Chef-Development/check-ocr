# Brief 10: the working reader

Run this in one fresh session. Stop when the report is pushed. Nothing is trained and no set is rendered.

## Goal

Everything measured so far ran in Python. Build the thing the project is for: a photo of a check goes into the Node.js layer, structured fields and a pass-or-review decision come out, with a page to try it on. Use the brief 08 adapter as it is, and prove the Node.js layer gives the same answers as the Python reading on the development checks.

## Decisions already made

1. **Two processes.** A model server in Python, and the Node.js layer that calls it. The Node.js layer owns everything else: turning, cropping, the rules, the decision, the page.
2. **The model server speaks the OpenAI chat-completions API** (`GET /v1/models`, `POST /v1/chat/completions`, images as data URLs), so it can later be swapped for another server without touching Node.js. It uses only what is already in `.venv`: the standard library's HTTP server and `training/model.py`, no new Python package. It listens on 127.0.0.1, serves one request at a time, decodes greedily, honours `max_tokens`, and always applies the repeat stop of `training/reading.py`. It cannot constrain the output to a schema, so it ignores `response_format`; Node.js validates what comes back.
3. **The adapter** is `models/08/qwen3-vl-2b/adapter`, set by an environment variable so a later adapter drops in.
4. **The reading is report 07's mode D,** step for step: whole photo, locate, turn an upside-down photo and start again, the three crops kept clear of the other amount, two readings of the bank numbers.
5. **One rule is added** (report 08's bank-number question). When the two routing readings differ and exactly one passes its check digit, the routing, account and check numbers of that reading are served. The check still goes to review, because the readings differ.
6. **The decision is `training/reading.py`'s `accept`,** unchanged: the routing check, the two readings of routing and account agree, the amounts parse and agree, the date parses, the payee is present, the signature is present, and a check with no MICR line never passes.
7. **One source for the numbers both sides need.** The margins, shrink steps, crop size, upscale limit and token limits move from `training/crops.py` and `training/reading.py` into `node/reading.json`, read by both, as `node/prompts.json` already is.
8. **Node.js in WSL:** the current LTS from nodejs.org as a tarball, checked against its published SHA-256, unpacked under `~/.local` with `node`, `npm` and `npx` linked into `~/.local/bin`. No sudo, no version manager, no global packages. The one npm dependency is `sharp`, for decoding, turning, cutting and scaling images. Commit `package-lock.json`.
9. **Three outcomes, not two** (the owner's rule, 7 December): `pass`, `review` and `reject`. A check is rejected, with no human review, when its routing or account number as served cannot be a real one:
   - **routing:** missing, not exactly nine digits, all zeros, first two digits outside 00 to 12, 21 to 32, 61 to 72 and 80, or a failed check digit. `routingValid` already tests all of this;
   - **account:** missing, anything but digits (spaces and dashes between digits are dropped first), or fewer than 5 or more than 17 digits. The lower limit was 4; US account numbers run from 5 to 17 digits and have no single fixed length;
   - **account, per bank:** the caller may pass `accountLengths`, a map from a routing number to the account lengths that bank uses. It is empty by default. When a bank is listed, any other length is rejected.

   Everything else that fails is `review` as before, including two readings that differ. `pass` is unchanged. Each rejection gives its reasons in plain words. Write the rule once in `node/rules.js` and once in the Python port, with the same test cases on both sides, and report how many development checks fall in each outcome. The page shows a rejection differently from a review.
10. **Not in this brief:** the input checks for blurred photos, batching in the server, confidence, and the date window. They come with the calibration set.

## Rules

- Same as brief 09: the repo's `.venv`, `HSA_ENABLE_DXG_DETECTION=1`, nothing committed from `data/`, `models/` or `runs/`, no `node_modules`.
- Read the development set and its manifest only.
- Check that nothing else is using the GPU before loading the model. If something is, say so in the report.

## Part 1: the model server

`python -m serving.server` loads the model and adapter once and serves. Requests with no image, a bad data URL or an unknown model get a 400 with a reason. Test the request handling with a stub in place of the model.

## Part 2: the Node.js layer

- **`node/pipeline.js`:** `readCheck(image)` runs decision 4 and returns the twelve fields as served, both readings of the bank numbers, the boxes, whether the photo was turned, the decision with its reasons, and the time each step took. Crops and turned photos go to the server as PNG, so nothing is compressed twice. The photo itself goes as it came.
- **`node/rules.js`:** add the two-readings rule and decision 5. Keep the strict parsing as it is.
- **Geometry must match Python exactly.** Have Python write a fixture of a few hundred random boxes and image sizes with the rectangles, shrink factors, scale and turned boxes it computes; the Node.js test reproduces every number.
- **The page** (`node/public/index.html`): choose a photo, see the decision first and its reasons in plain words, then the fields, the two amounts side by side, both readings of the bank numbers, and the three crops the model read. No framework.
- **Tests** with a fake model server: an upside-down photo is turned once and read again, a missing box falls back to the whole-photo reading, each rule of the decision, decision 5 in each of its cases, and a reply that is not valid JSON goes to review and does not crash.

## Part 3: does Node.js give the same answers?

`node node/evaluate.js --set development` reads all 180 development checks through the running pipeline, one at a time, and scores them with the same definitions as `training/scoring.py`.

Report, beside report 08's Python numbers for the same adapter in mode D:

- the primary measure, routing, account, check number, amount, figures, words, date and payee, standard and plain-paper checks;
- the accept decision: passes, passes with routing, account or amount wrong, and the reasons for review;
- every check where Node.js and Python differ in any served field or in the decision, with both values and the cause. Scaling in `sharp` and in PIL will not be identical to the last pixel, so a few readings may differ; say how many and why;
- what decision 5 changed, check by check;
- seconds per check, one request at a time, with the split by step.

## Part 4: running it

`scripts/demo.sh` starts the model server and the Node.js server, waits until both answer, and prints the address of the page. Stopping it stops both. Add "Run the reader" to the README: the two commands, the environment variables, and what the JSON holds.

Then try it: start it, send three development photos to the page's endpoint, and put one request and its JSON in the report.

## Output

Write `reports/10-working-reader.md` once, when everything is finished: what was built, how Node.js was installed and its version, the parity tables and every difference, the timings, how to run it, and questions for the project owner only if a decision is needed.

Commit the code, tests, fixtures, `package-lock.json` and the report to `main`, push, and stop.
