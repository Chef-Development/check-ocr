# Report 11: the deposit portal

These are development and probe results, **not test results.** Only the development and probe sets and the development manifest were read. Nothing was trained and no set was rendered. The adapter is brief 08's, `models/08/qwen3-vl-2b/adapter`, unchanged.

## Result

- **The reader's page is now a deposit form.**
  1. The customer takes or chooses a photo.
  2. The reader fills the form, and every empty field says why in plain words.
  3. The customer corrects the form and confirms each amber flag.
  4. On submit, a rules gate on the server ends the deposit one of three ways: **refused** (HTTP 422, nothing stored), **accepted**, or **held** for staff.
  5. The server stores the photo as read, the reading, what was submitted, each edit, the flags with their confirmations, the status, the time and the adapter.
- **One function decides:** `decide` in `node/deposit.js`, behind both `/api/validate` and `/api/submit`.
  - It judges against the reading the server stored.
  - From the client it takes only the seven values and the list of confirmed flags.
- **The 1,000 probes (QA 3), with report 08's recorded replies:**
  - **No probe is accepted.** Every probe's two amounts differ, and the amount field starts empty on all 1,000.
  - **943 end held.** The other **57 are refused**, never accepted, for errors this customer does not fix:
    - 34: no date the gate accepts;
    - 21: no payee;
    - 2: bank numbers read two ways.
  - A customer who also fixes those fields gets **965 held**. The last 35 checks have no payee (21) or no date (14) written on them at all (see the question below).
  - **The brief's "every one must end held" is therefore met by none accepted, not by all held.**
- **The 180 development checks (QA 4), with brief 10's recorded replies:**

  | Customer | Refused | Held | Accepted | Accepted with routing, account or amount wrong |
  |---|---|---|---|---|
  | Submits as filled, confirms every flag | 41 | 4 | 135 | **0** |
  | Types the label's value wherever the form is wrong or empty | 22 | 23 | 135 | **0** |

  - **The form never started with a wrong routing number, account number or amount.** Where the reading did not stand behind one, the field started empty (3 routing, 2 account, 18 amounts).
  - **Staff would see 23 of 180 deposits** from the second customer: 16 for amounts read differently, 6 for no signature, 3 for bank numbers read two ways, 1 for an amount read once (a check can have several).
  - **22 deposits stay refused** even with every field the label has typed:
    - the 15 plain-paper checks, whose labels have no bank numbers to type;
    - 7 standard checks with no payee or no date written on them.
- **Live (QA 5).** Four development photos went through read, validate and submit with both servers running:
  - the clean check: accepted;
  - amounts that disagree: refused until the amount was typed and both flags confirmed, then held;
  - the blurred check: routing number read two ways, held;
  - plain paper: refused until the bank numbers were typed, then held.
  - **A sideways phone photo with EXIF orientation 6** gave the same twelve fields and the same form as the upright photo, and was accepted.
- **Tests:**
  - `npm test`: **127 tests, all pass** (47 before). New: 64 gate tests (61 fixture cases and 3 others), 11 API tests, 4 page tests, and one more helper file that `node --test` counts as a test. Two pipeline tests check the new keys.
  - `python -m unittest`: **242 tests, OK**, unchanged.
- **GPU:** nothing else was using the card before the model loaded (15.53 of 16.98 GB free; the Windows desktop holds the rest).

## What was built

### The form's starting values: `startForm` in `node/deposit.js`

`POST /api/read` computes the starting values once and stores them with the reading. A field is filled only when the reading stands behind it; otherwise it is empty, and the server sends the reason with it:

| Field | Filled when | Empty because (code: the words, with what was read) |
|---|---|---|
| Routing, account | both readings agree and the number passes brief 10's reject rule, with the bank's own lengths for the account | `no_number_line`: "We could not find the line of numbers at the bottom of this check. Type the routing number from your check." |
| | | `two_readings`: "We read this number two ways, 061893201 and 061893204. Type the one on your check." |
| | | `one_reading`: "We read the account number only once, as 12345678, so we could not check it. …" |
| | | `not_read`: "We could not read the routing number. …" |
| | | `cannot_be_real`: "We read the routing number as 28596411, but that cannot be right: a routing number has exactly nine digits. …" (one ending per reject reason) |
| Amount | the figures and the words both parse and agree | `amounts_differ`: "The amount in numbers ($125.00) and in words (One hundred fifty-two and 00/100) do not match. Enter the check's amount." |
| | | `one_amount`: "We read the amount in numbers as $125.00, but we could not read the amount in words." Or "…could not make sense of the amount in words, which we read as "One hunderd twenty-five"." |
| | | `no_amount`: "We could not read the amount." (and what was read, if anything was) |
| Date | the date read is a real date (filled as YYYY-MM-DD, for the date picker) | `not_read`: "We could not read the date." |
| | | `not_a_date`: "We read the date as "4/1/12026", which is not a real date." |
| Check number, payee, memo | something was read | `not_read`, worded per field ("Type it if your check has one" for the check number and memo) |
| Every field | | `unreadable`: "We could not read this check. Type the … from your check." (the whole-photo reply was not JSON) |

- **Read only beside the form:**
  - the payer's name and address, and the bank's name;
  - the photo, served back from the server, with the model's boxes;
  - the three crops, with what each was read as.
- **Decision 5 of brief 10 does not fill the form.** It chooses which reading the reader serves when the two routing readings differ. The form leaves those fields empty and shows both readings.

### The gate: `decide` in `node/deposit.js`

**Errors block the submit.** Each carries a field, a code and a sentence:

| Field | Errors |
|---|---|
| Routing | missing; not exactly nine digits (spaces count); all zeros; unassigned prefix; failed check digit. Brief 10's `routingProblem`, unchanged. |
| Account | missing; not digits once spaces and dashes are dropped; under 5 or over 17 digits; a length its bank does not use ("This bank's account numbers have 10 or 12 digits."). Brief 10's `accountProblem`, keyed by the routing number submitted. |
| Amount | missing; not dollars and cents (whole dollars, or dollars and exactly two cents digits, with an optional `$` and thousands commas); zero |
| Date | missing; not a real date (`isoDate`, the reader's own parse) |
| Payee | empty |
| Check number | anything but digits, when given |
| Any flag | not confirmed (`flag_not_confirmed`, naming the flag) |

**Flags hold the deposit.** Each is amber on the page with its own confirmation box:

| Flag | Raised when | Field |
|---|---|---|
| `amounts_disagree` | the figures and words both parse and differ | amount |
| `amount_read_once` | only one of them parses | amount |
| `amount_not_read` | neither parses | amount |
| `no_signature` | `signature_present` is not true | none |
| `no_number_line` | locate found no MICR line | none |
| `routing_number_readings_differ`, `account_number_readings_differ` | the two readings differ (when the number line was found) | that field |
| `routing_number_changed`, `account_number_changed`, `amount_changed` | the value submitted differs from the starting value: "You changed the amount from $125.00 to $150.00.", or, typed into an empty field, "You typed the routing number (011000015). We could not read one we were sure of." | that field |
| `unusable_reading` | the whole-photo reply was not JSON | none |

- **Edits** are compared by meaning:
  - `1234-5678` is the same account number as `12345678`;
  - `125` is the same amount as `125.00`;
  - `12/01/2026` is the same date as `2026-12-01`.
- Every edit is recorded with its old and new value. An edit to the date, payee, memo or check number is not a flag.
- **The outcome:** any error gives `refused`; otherwise any flag gives `held`; otherwise `accepted`.
- **A confirmation for a flag that is not raised is ignored.**
- **What is taken from the client:**
  - the seven values: a value that is not a string counts as empty, and every other key is dropped;
  - the confirmations: an array of strings, anything else ignored.

### The server: `node/server.js`

| Route | What it does |
|---|---|
| `POST /api/read` | Reads the photo (unchanged input rules) and stores the reading, the photo and the starting form under a random id for 30 minutes (`READING_MINUTES`). Returns `reading_id`, `expires`, `form`, `check` (the starting values judged) and `reading` (brief 10's full result, plus `model`, `orientation` and `micr_line_found`). |
| `GET /api/readings/<id>/photo` | The photo as read, for the page. |
| `POST /api/validate` | Errors, flags and edits for a set of values. Stores nothing. |
| `POST /api/submit` | The same function. 422 with the errors, or 201 with the deposit id and status. |

- **Refusals:**
  - an unknown or expired reading id: 404 (`reading_unknown`);
  - a JSON body over 64 KB: 413;
  - a body that is not JSON: 400.
- **A reading makes one deposit.** It is removed once its deposit is written. A second submit while the first is being written gets a 409.
- **The page and its script** are served with `Content-Security-Policy: script-src 'self'`, `nosniff` and `no-referrer`.
- `ACCOUNT_LENGTHS` names a JSON file of per-bank lengths, used by both the reader and the gate. `DEPOSITS_DIR` moves the store.

### The store: `node/store.js`

- **Readings** are kept in memory, at most 100, each expiring after 30 minutes.
- **Deposits** go to disk. Each folder is written in full under a temporary name, then renamed, then its index line is appended.
- The company replaces this module with its own; the server calls only `add`, `get`, `remove` and `save`.

### The photo's orientation (decision 9)

- `images.js`'s `orient` reads the EXIF orientation before anything else.
- **Tags 2 to 8:** the photo is turned with sharp. The turned pixels are what is decoded, sent to the model, stored and shown, as PNG.
- **No tag, or tag 1 (nothing to turn):** the photo goes as it came, byte for byte, as in brief 10.
- The page shows the stored photo with `image-orientation: none`, so its boxes line up either way.

### The page: `node/public/index.html` and `app.js`

- **One page, no framework.**
  - Two buttons: "Take a photo" (`capture="environment"`, which opens the camera on a phone) and "Choose a photo". Both accept JPEG and PNG.
  - One column under 760 px, so the photo comes first, then the form. Inputs are 44 px or taller, with numeric keyboards for the numbers.
  - The date uses the date picker.
- **Each field shows:**
  - the reason it is empty, in a grey-blue note;
  - its errors in red under it, with a red border;
  - its flags in amber, each with "I have checked this against my check, and it is right."
  - Flags with no field (signature, number line, unusable reading) sit above the submit button.
- **Validation as the customer types:**
  - the page asks `/api/validate` 250 ms after each change, and only the latest answer is shown;
  - the submit button stays off while an answer is pending or while there is any error, and a line under it says what is left;
  - changing the routing number, account number or amount clears the confirmation of that field's own "changed" flag, since its words change.
- **After submitting:** "Deposit accepted" and the reference, or "Deposit received: our staff will check it" with the flags.
- **Text is text.** The script builds everything with `createElement` and `textContent`; nothing read from a check, and no message, goes through HTML. The script is a separate file, so the page has no inline script for the policy to allow.

## QA 1: the deciding function, case by case

`node/test/fixtures/deposits.json` holds **61 cases.**

- **What a case is:** a patch to a base reading, the values the customer submits, the flags confirmed (`"all"` or a list), and the expected outcome. That outcome is the status, the errors (`field:code`, or `flag:<code>` for an unconfirmed flag), the flags and the edited fields, with exact wording where it matters.
- **How it runs:** `node/test/deposit.test.js` runs every case.
  - It checks that every empty field has a reason and that no filled one does.
  - A final test checks that the cases together reach **every empty reason (10), every error (18) and every flag (11)** the module can give.

| Group | Cases |
|---|---|
| Every reason a field can be empty for | the reading not usable; no number line; read two ways; read once; not read with the line found; agreed but not nine digits; agreed but failing the check digit; agreed but too short; agreed but a length the bank does not use; amounts differ; only the figures; only the words; words that are not an amount; neither amount; neither makes sense; no date; a date that is not real; no check number; no payee; no memo |
| Every error | routing missing, 8 digits, with spaces, all zeros, prefix 50, check digit; account missing, a letter, 4 digits, 18 digits; amount missing, `12.5`, `twelve`, `-125.00`, `0.00`; date missing, `2026-02-30`; payee of spaces; check number `10O1` |
| Every flag | each of the eleven, including no signature as `false` and as `null` |
| An edit to each field | routing, account and amount (flagged); check number, date, payee and memo (recorded, not flagged); retypings that mean the same (`1234-5678`, `125`, `12/01/2026`) are not edits |
| Confirmations | for flags not raised (ignored, accepted); none given (refused); one of two (refused with the other); five flags confirmed one by one |
| Amounts that disagree, resolved each way | the figures typed (held), the words typed (held) |
| Per-bank lengths | a length the bank uses; one it does not; another bank's list; the list of the bank the customer typed |
| Untrusted input | a number instead of a string; extra keys; a made-up reading, form and status in the body |

`deposit.test.js` also tests the amount parser on 17 strings.

## QA 2: the API, with the fake model server

`node/test/server.test.js`, 16 tests, all with the fake model server and a temporary deposits folder:

- **A refused submission stores nothing.**
  - A routing number that fails its check digit gets a 422 with its error, and the folder stays empty.
  - The same reading can then be fixed and submitted.
- **An accepted deposit is stored with the right record:**
  - the photo byte for byte as sent;
  - `reading.json` with every crop's reply and no crop image;
  - `deposit.json` with the submitted values, cents, the memo edit, no flags, the starting form, the adapter, the reading id and the time;
  - one index line.
  - A second submit of the same reading is a 404, and still only one deposit exists.
- **A held deposit is stored with its flags and their confirmations.** The amounts disagree and there is no signature.
  - Confirming two of three flags gets a 422 naming the third, and nothing is stored.
  - Confirming all three gives a 201 `held`, a record with all three `confirmed: true`, the amount edit from empty to `152.00`, and a `held` index line.
- **A reading the client makes up is ignored.** The body carries a clean reading, an empty form, `status: "accepted"` and no flags, on a check with no signature.
  - Validate still asks for the signature flag.
  - Submit holds the deposit.
- **Extra fields are dropped:**
  - extra keys inside `values` (payer name, signature, HTML);
  - a client-chosen deposit id, time and adapter.
  - None of them appears anywhere in the stored record.
- **An unknown reading id is refused:** an all-zero id, `nonsense`, a missing id and a number each get a 404 on both routes. **An expired one** is refused on validate, submit and the photo route, and nothing is stored.
- **A check whose text holds HTML shows as text:**
  - a payee of `<img src=x onerror="alert(1)">`, a memo of `<script>…</script>` and a payer name of `<b>Bo</b>` come back as those exact strings;
  - the page has exactly one script tag, `<script src="/app.js"></script>`, and the policy allows no inline script;
  - `app.js` uses none of `innerHTML`, `outerHTML`, `insertAdjacentHTML`, `document.write`, `eval`, `new Function`, `srcdoc`, `DOMParser` or `createContextualFragment`.
- **EXIF:** a 600 × 300 photo stored sideways with orientation 6 is turned before the model sees it.
  - The model gets a PNG of 600 × 300 with the red corner top left.
  - The photo route returns the PNG.
  - A photo with no tag goes to the model byte for byte.
- Brief 10's input tests still hold: the raw body and JSON; a GIF, non-JSON and an oversized photo refused before the model is asked; a 502 for a model server error; a timeout.

**The page itself, without a browser.** No browser is installed here, so `node/test/page.test.js` runs `app.js` against a small DOM written for the test (`fake-dom.js`, no dependency), the real server and the fake model. Setting `innerHTML` or `outerHTML` on that DOM throws. Four tests:

1. **A clean check:** the fields are filled, the submit button turns on with "Ready to submit.", and submitting shows "Deposit accepted" and stores the deposit.
2. **The amounts disagree and the payee holds HTML:**
   - the payee input holds the HTML as text;
   - the empty amount shows its reason, a red "Enter the amount of the check.", and an amber flag;
   - the button stays off; typing an amount clears the red;
   - ticking both boxes turns the button on;
   - changing the amount again unticks only its "changed" flag;
   - submitting shows the held message with the flag.
3. **A photo the server cannot decode** says "We could not read this photo. Please try another one."
4. **Every element the script looks up by id is in the page,** and the file input offers the camera.

## QA 3: the 1,000 probes, without the GPU

**How it was run.** `node node/deposit-replay.js --today 2026-12-08`:

- **Input:** report 08's recorded mode D replies (`runs/08/generate/new-adapter/probes.jsonl`). For each probe it takes the whole-photo reply (the turned photo's for the 34 that were turned), the locate reply (parsed with `geometry.js`) and the three crop replies.
- **What runs:** `conclude` in `pipeline.js`, then `startForm` and `decide`.
  - `conclude` is brief 10's merge, decision 5 and decision, moved out of `readCheck` unchanged so the replay runs the same code.
  - Replayed over brief 10's 180 recorded readings, it gives the same fields, bank readings and kept fields on all 180.
- **The customer:** submits the form as filled, types the check's figures (the label's `amount_numeric`) where the amount is empty, and confirms every flag.

| Customer | Held | Refused | Accepted |
|---|---|---|---|
| **As the brief defines** | **943** | 57 | **0** |
| Also types the label's value into every other wrong or empty field | 965 | 35 | 0 |

- **Where the amount stood:** the amount field started empty on all 1,000. On 995 the two amounts were read as different amounts; on 5 only one parsed. Typing the figures raised `amount_changed` on all 1,000.
- **Why 57 are refused** (a probe can have several):

  | Error | Probes |
  |---|---|
  | Date missing: the date read was not a real date (20) or was not read (14) | 34 |
  | Payee missing | 21 |
  | Routing and account numbers missing (read two ways) | 2 |

- **The 35 still refused with every field typed:** the probe set has 21 checks with no payee and 14 with no date written. The customer cannot type what the check lacks, and the gate requires both (see the question).
- **The five probes with one amount read:**
  - 0219-04: figures `33,20`;
  - 0225-06: words `Ten And Zero`;
  - 0236-03: words `FIFTEEN FOUR AND 79/100`;
  - 0293-02: words `Party Six Only`;
  - 0300-07: figures `9,07.40`.

  All five are held, with `amount_read_once` and `amount_changed`.
- **Other flags among the 1,000:** `no_signature` 30, routing and account readings differ 2 each.

## QA 4: the 180 development checks, without the GPU

Brief 10's run saved every reply, so the replay needs no GPU. Before playing any customer, it checks each check's served fields, bank readings and kept fields against the recorded run: all 180 match.

**The customer who submits the form as filled and confirms every flag:**

| | Refused | Held | Accepted | Accepted, routing wrong | Accepted, account wrong | Accepted, amount wrong |
|---|---|---|---|---|---|---|
| Standard (165) | 26 | 4 | 135 | 0 | 0 | 0 |
| Plain paper (15) | 15 | 0 | 0 | | | |
| **All (180)** | **41** | **4** | **135** | **0** | **0** | **0** |

- **The 135 accepted are exactly the checks brief 10's reader passes.** Each was compared with its label: routing, account and amount all right.
- **Held (4):** 0018-00, 0019-02, 0023-00 and 0031-02. Each has only `no_signature`.
- **Refused (41), by the errors left unfixed** (a check can have several):

  | Error | Checks |
  |---|---|
  | Amount missing | 18 |
  | Routing number missing | 18 |
  | Account number missing | 17 |
  | Date missing | 6 |
  | Payee missing | 4 |

**The customer who types the label's value wherever the form is wrong or empty, and confirms every flag:**

| | Refused | Held | Accepted | Accepted with routing, account or amount wrong |
|---|---|---|---|---|
| Standard (165) | 7 | 23 | 135 | 0 |
| Plain paper (15) | 15 | 0 | 0 | |
| **All (180)** | **22** | **23** | **135** | **0** |

**How often a customer has to fix each field** (standard checks, of 165):

| Field | Empty at start | Filled but wrong | Why |
|---|---|---|---|
| Routing number | 3 | **0** | read two ways: 0035-02, 0040-00, 0051-01 |
| Account number | 2 | **0** | read two ways: 0040-00, 0051-01 |
| Amount | 17 | **0** | 16 read as different amounts (8 are mismatched on the check itself); 1 read once (0011-00) |
| Check number | 0 | 1 | 0040-00's blurred number line |
| Date | 0 | 13 | the date read was a different real date |
| Payee | 0 | 8 | spelled differently from the label, folded |
| Memo | 0 | 18 | the same |

- On plain paper the amount was empty on 1 check, the date empty on 1 and wrong on 2, the payee wrong on 1, the memo wrong on 4.
- **What staff would see: 23 held deposits** out of 165 standard checks:

  | Flag | Deposits |
  |---|---|
  | `amounts_disagree` | 16 |
  | `no_signature` | 6 |
  | Routing readings differ | 3 |
  | Account readings differ | 2 |
  | `amount_read_once` | 1 |
  | `amount_changed` (with the amount flags) | 17 |
  | Routing and account changed (typed) | 3 and 2 |

- **Refused even with every label value typed (22):**
  - **the 15 plain-paper checks.** Their labels have no routing or account number: the synthetic plain-paper check has no bank numbers anywhere, so there is nothing to type. Decision 10 has the customer type them; a real customer would need them from the payer;
  - 0003-01 and 0003-02: no payee on the check;
  - 0008-02, 0009-01, 0051-01, 0053-02 and 0056-02: no date on the check.

**Starting form, why fields were empty** (all 180):

| Field | Reasons (checks) |
|---|---|
| Routing | `no_number_line` 15, `two_readings` 3 |
| Account | `no_number_line` 15, `two_readings` 2 |
| Check number | `not_read` 15 (plain paper) |
| Amount | `amounts_differ` 17, `one_amount` 1 |
| Date | `not_read` 5, `not_a_date` 1 |
| Payee | `not_read` 4 |
| Memo | `not_read` 85 (85 labels have no memo) |

## QA 5: live

- **Setup:**
  - Started both servers with `DEMO_LOGS=runs/11/demo scripts/demo.sh`, after checking that the card was free.
  - Took five photos through `POST /api/read`, `/api/validate` and `/api/submit`, confirming every flag `validate` raised.
  - Stopped both with SIGINT ("stopped"; no process left).
- **The servers' own times:** the first read after start took 12.8 s, and the others 7.2 to 10.6 s, as in brief 10.

| Photo | What it is | Read (s) | Form | Customer | Outcome |
|---|---|---|---|---|---|
| 0001-01 | clean | 12.8 | all filled | submits as filled | **accepted** |
| 0002-00 | amounts disagree on the check (45.57 in numbers, forty-five and 37/100 in words) | 9.9 | amount empty: "The amount in numbers ($45.57) and in words (Forty Five And 37/100) do not match. Enter the check's amount." | submits as filled | **422**: "Enter the amount of the check." |
| | | | | types 45.37 | **held**: `amounts_disagree`, `amount_changed` |
| 0035-02 | blurred (motion 5.35 px) | 10.6 | routing empty: "We read this number two ways, 326209262 and 326289262. Type the one on your check." | types 326289262 | **held**: routing readings differ, routing typed |
| 0024-01 | plain paper | 7.2 | routing and account empty: "We could not find the line of numbers at the bottom of this check. …"; check number not read | submits as filled | **422**: routing and account missing |
| | | | | types 011000015 / 12345678 (the check has none; the customer types numbers of their own) | **held**: `no_number_line`, both numbers typed |
| 0001-01 turned to portrait, EXIF orientation 6 | a phone photo held sideways | 10.3 | the same form as the upright photo | submits as filled | **accepted** |

- **The sideways photo:**
  - `orientation: {exif: 6, applied: true}`, size 1640 × 1230 as upright;
  - the same twelve fields and the same form as the upright photo;
  - it was stored as `photo.png`, which differs from the upright JPEG by a mean 0.17 levels, from recompressing the sideways copy.
- **The reader's own decision** on these photos was pass, review, review, reject and pass. The plain-paper check is the reader's `reject`: the form takes it as decision 10 says.
- **The index** after the run:

  ```
  {"id":"20261208-052835Z-f14b4217","time":"2026-12-08T05:28:35.451Z","status":"accepted","amount_cents":6460,"flags":[],"edited":[],"adapter":"models/08/qwen3-vl-2b/adapter"}
  {"id":"20261208-052842Z-89c4908d","time":"2026-12-08T05:28:42.430Z","status":"held","amount_cents":4537,"flags":["amounts_disagree","amount_changed"],"edited":["amount"],"adapter":"models/08/qwen3-vl-2b/adapter"}
  {"id":"20261208-052853Z-17d93013","time":"2026-12-08T05:28:53.031Z","status":"held","amount_cents":600,"flags":["routing_number_readings_differ","routing_number_changed"],"edited":["routing_number"],"adapter":"models/08/qwen3-vl-2b/adapter"}
  {"id":"20261208-052900Z-68289de9","time":"2026-12-08T05:29:00.265Z","status":"held","amount_cents":66000,"flags":["no_number_line","routing_number_changed","account_number_changed"],"edited":["routing_number","account_number"],"adapter":"models/08/qwen3-vl-2b/adapter"}
  {"id":"20261208-052907Z-d79595c3","time":"2026-12-08T05:29:07.687Z","status":"accepted","amount_cents":6460,"flags":[],"edited":[],"adapter":"models/08/qwen3-vl-2b/adapter"}
  ```

### One full exchange: development-0002-00, amounts that disagree

**1. Read.**

```
curl -s --data-binary @data/sets/development/development-0002-00.jpg \
     -H 'content-type: image/jpeg' http://127.0.0.1:3000/api/read
```

The three crop images are shortened; each is a complete PNG data URL in the reply.

```json
{
 "reading_id": "79e14326-5f51-4827-9bcf-804592498171",
 "expires": "2026-12-08T05:58:42.416Z",
 "form": {
  "values": {
   "routing_number": "277465452", "account_number": "93601913454", "check_number": "2361",
   "amount": "", "date": "2027-01-03", "payee": "Jacobs And Jordan", "memo": "fortune"
  },
  "empty": {
   "amount": {
    "code": "amounts_differ",
    "text": "The amount in numbers ($45.57) and in words (Forty Five And 37/100) do not match. Enter the check’s amount.",
    "read": {"figures": "45.57", "words": "Forty Five And 37/100"}
   }
  },
  "shown": {"payer_name": "Jenna Olson", "payer_address": "6935 Sage Ct\nDayton, WV 45184", "bank_name": "Starlinghollow Bank"}
 },
 "check": {
  "status": "refused",
  "errors": [
   {"field": "amount", "code": "amount_missing", "text": "Enter the amount of the check."},
   {"field": "amount", "code": "flag_not_confirmed", "flag": "amounts_disagree", "text": "Please confirm this before you submit."}
  ],
  "flags": [
   {"code": "amounts_disagree", "field": "amount",
    "text": "The amount in numbers ($45.57) and the amount in words (Forty Five And 37/100) on this check were read as different amounts.",
    "confirmed": false}
  ],
  "edits": []
 },
 "reading": {
  "decision": "review",
  "reasons": [{"code": "amounts disagree", "text": "The amount in figures and the amount in words disagree."}],
  "review_reasons": [{"code": "amounts disagree", "text": "The amount in figures and the amount in words disagree."}],
  "fields": {
   "routing_number": "277465452", "account_number": "93601913454", "check_number": "2361",
   "amount_numeric": "45.57", "amount_written": "Forty Five And 37/100", "date": "01/03/2027",
   "payee": "Jacobs And Jordan", "payer_name": "Jenna Olson", "payer_address": "6935 Sage Ct\nDayton, WV 45184",
   "bank_name": "Starlinghollow Bank", "memo": "fortune", "signature_present": true
  },
  "amounts": {"figures_cents": 4557, "words_cents": 4537},
  "bank": {
   "routing_number": {"whole": "277465452", "crop": "277465452", "agree": true},
   "account_number": {"whole": "93601913454", "crop": "93601913454", "agree": true},
   "check_number": {"whole": "2361", "crop": "2361", "agree": true},
   "served_from": "crop", "rule": null, "before_rule": null
  },
  "whole_reading_valid": true,
  "micr_line_found": true,
  "kept": {},
  "problems": [],
  "model": "models/08/qwen3-vl-2b/adapter",
  "orientation": {"exif": null, "applied": false},
  "turned": false,
  "turn_rule": "micr",
  "image_size": [1760, 1320],
  "boxes": {"photo": {"micr_line": [129, 660, 611, 722], "amount_numeric": [660, 436, 769, 475], "amount_written": [146, 502, 511, 561]}},
  "boxes_on_photo": {
   "micr_line": [227.04000000000002, 871.2, 1075.36, 953.04],
   "amount_numeric": [1161.6000000000001, 575.52, 1353.44, 627],
   "amount_written": [256.96, 662.64, 899.36, 740.5200000000001]
  },
  "locate_valid": true,
  "crops": {
   "micr_crop": {"rect": [182.02800000000008, 842.556, 1120.3719999999998, 981.684], "shrink": 1, "size": [1330, 197],
                 "image": "data:image/png;base64,iVBORw0KGgoAAAANSU...",
                 "reply": "{\"routing_number\": \"277465452\", \"account_number\": \"93601913454\", \"check_number\": \"2361\"}"},
   "amount_numeric_crop": {"rect": [1133.286, 557.502, 1381.7540000000001, 645.018], "shrink": 1, "size": [866, 303],
                           "image": "data:image/png;base64,iVBORw0KGgoAAAANSU...", "reply": "{\"amount_numeric\": \"45.57\"}"},
   "amount_written_crop": {"rect": [214.12599999999992, 635.382, 942.1940000000001, 767.7780000000001], "shrink": 1, "size": [1198, 219],
                           "image": "data:image/png;base64,iVBORw0KGgoAAAANSU...", "reply": "{\"amount_written\": \"Forty Five And 37/100\"}"}
  },
  "replies": {
   "full": "{\"routing_number\": \"277465452\", \"account_number\": \"93601913454\", \"check_number\": \"2361\", \"amount_numeric\": \"45.57\", \"amount_written\": \"Forty Five And 37/100\", \"date\": \"01/03/2027\", \"payee\": \"Jacobs And Jordan\", \"payer_name\": \"Jenna Olson\", \"payer_address\": \"6935 Sage Ct\\nDayton, WV 45184\", \"bank_name\": \"Starlinghollow Bank\", \"memo\": \"fortune\", \"signature_present\": true}",
   "locate": "{\"micr_line\": [129, 660, 611, 722], \"amount_numeric\": [660, 436, 769, 475], \"amount_written\": [146, 502, 511, 561]}",
   "micr_crop": "{\"routing_number\": \"277465452\", \"account_number\": \"93601913454\", \"check_number\": \"2361\"}",
   "amount_numeric_crop": "{\"amount_numeric\": \"45.57\"}",
   "amount_written_crop": "{\"amount_written\": \"Forty Five And 37/100\"}"
  },
  "timings_ms": {"decode": 9.1, "full": 4981.7, "locate": 2540.9, "cut": 32.1, "micr_crop": 1309.3,
                 "amount_numeric_crop": 411.8, "amount_written_crop": 590.8, "total": 9877.7},
  "seconds": 9.885315884999997
 }
}
```

**2. Validate** as the customer types the check's amount (45.37, the amount in words):

```
POST /api/validate
{"reading_id": "79e14326-5f51-4827-9bcf-804592498171",
 "values": {"routing_number": "277465452", "account_number": "93601913454", "check_number": "2361", "amount": "45.37",
            "date": "2027-01-03", "payee": "Jacobs And Jordan", "memo": "fortune"},
 "confirmations": []}
```

```json
{
 "status": "refused",
 "errors": [
  {"field": "amount", "code": "flag_not_confirmed", "flag": "amounts_disagree", "text": "Please confirm this before you submit."},
  {"field": "amount", "code": "flag_not_confirmed", "flag": "amount_changed", "text": "Please confirm this before you submit."}
 ],
 "flags": [
  {"code": "amounts_disagree", "field": "amount",
   "text": "The amount in numbers ($45.57) and the amount in words (Forty Five And 37/100) on this check were read as different amounts.",
   "confirmed": false},
  {"code": "amount_changed", "field": "amount", "text": "You typed the amount ($45.37). We could not read one we were sure of.", "confirmed": false}
 ],
 "edits": [{"field": "amount", "old": "", "new": "45.37"}]
}
```

**3. Submit** with both flags confirmed:

```
POST /api/submit
{"reading_id": "79e14326-5f51-4827-9bcf-804592498171", "values": { …the same… },
 "confirmations": ["amounts_disagree", "amount_changed"]}
```

```json
HTTP 201
{
 "deposit_id": "20261208-052842Z-89c4908d",
 "status": "held",
 "errors": [],
 "flags": [
  {"code": "amounts_disagree", "field": "amount",
   "text": "The amount in numbers ($45.57) and the amount in words (Forty Five And 37/100) on this check were read as different amounts.",
   "confirmed": true},
  {"code": "amount_changed", "field": "amount", "text": "You typed the amount ($45.37). We could not read one we were sure of.", "confirmed": true}
 ],
 "edits": [{"field": "amount", "old": "", "new": "45.37"}]
}
```

The deposit's folder, `data/deposits/20261208-052842Z-89c4908d/`, holds `photo.jpg` (the photo as sent), `reading.json` and `deposit.json`:

```json
{
 "id": "20261208-052842Z-89c4908d",
 "status": "held",
 "time": "2026-12-08T05:28:42.430Z",
 "adapter": "models/08/qwen3-vl-2b/adapter",
 "reading_id": "79e14326-5f51-4827-9bcf-804592498171",
 "photo": "photo.jpg",
 "photo_turned_by_exif": false,
 "submitted": {"routing_number": "277465452", "account_number": "93601913454", "check_number": "2361", "amount": "45.37",
               "date": "2027-01-03", "payee": "Jacobs And Jordan", "memo": "fortune"},
 "normalized": {"routing_number": "277465452", "account_number": "93601913454", "check_number": "2361", "amount_cents": 4537,
                "date": "2027-01-03", "payee": "Jacobs And Jordan", "memo": "fortune"},
 "edits": [{"field": "amount", "old": "", "new": "45.37"}],
 "flags": [
  {"code": "amounts_disagree", "field": "amount", "text": "The amount in numbers ($45.57) and the amount in words (Forty Five And 37/100) on this check were read as different amounts.", "confirmed": true},
  {"code": "amount_changed", "field": "amount", "text": "You typed the amount ($45.37). We could not read one we were sure of.", "confirmed": true}
 ],
 "form_start": { …the form as /api/read returned it… },
 "reader": {"decision": "review", "reasons": [{"code": "amounts disagree", "text": "The amount in figures and the amount in words disagree."}]}
}
```

## QA 6: things to try on the page by hand

Start `scripts/demo.sh` and open `http://127.0.0.1:3000`. The photos are under `data/sets/development/`.

1. **A clean check:** `development-0001-01.jpg`.
   - Every field is filled, nothing is amber, and the button says "Ready to submit."
   - Submit: "Deposit accepted" and a reference. The folder of that name is in `data/deposits/`.
2. **Amounts that disagree:** `development-0002-00.jpg`.
   - The amount is empty with "The amount in numbers ($45.57) and in words (Forty Five And 37/100) do not match."
   - Type `45.37`. A second amber box appears ("You typed the amount").
   - The button turns on only when both boxes are ticked. Submit: "Deposit received: our staff will check it", with the two items.
3. **Format errors on the clean check:**
   - Change the routing number's last digit. A red "This is not a real routing number." appears, with an amber "You changed the routing number from … to …", and the button goes off.
   - Put the digit back: both go away.
   - Then try `1234` as the account number, `12.5` and `0` as the amount, and an empty payee.
4. **What is not an error:**
   - `1234-5678`-style dashes in an account number;
   - `$1,250.00` or `125` as an amount;
   - an empty check number or memo;
   - a different date or payee, which are recorded but give no amber box.
5. **The blurred check:** `development-0035-02.jpg`.
   - The routing number is empty with both readings, 326209262 and 326289262.
   - Type `326289262`, tick the two boxes, and submit: held.
6. **Plain paper:** `development-0024-01.jpg`.
   - Routing and account are empty: "We could not find the line of numbers at the bottom of this check."
   - The button stays off until both are typed in a valid form; then it is held.
7. **No signature:** `development-0018-00.jpg`. The form is filled, and one amber box above the button says no signature was found.
8. **A phone-width screen:** in the browser's device mode at about 375 px wide:
   - the photo comes first, then one column of fields;
   - the number fields open a number keyboard;
   - the date opens the date picker.
   - On a real Android phone, `adb reverse tcp:3000 tcp:3000` lets Chrome open the page. "Take a photo" should open the camera. The server listens on 127.0.0.1 only.
9. **A sideways photo:** take a portrait photo of a check with a phone, or rotate one in the phone's gallery, and upload it. The boxes should sit on the number line and the amounts, and the note says the photo was turned the way the phone saw it.
10. **An expired reading:** read a photo, wait 31 minutes (or start the server with `READING_MINUTES=1`), and change a field. The page says the reading has expired and asks for the photo again.

## Running it

- `scripts/demo.sh` starts both servers as in brief 10.
  - Its logs now go to `runs/demo/` (`DEMO_LOGS`).
  - Its ready line now says "deposit page ready".
- **The Node.js server** also reads:
  - `DEPOSITS_DIR` (default `data/deposits`);
  - `ACCOUNT_LENGTHS`, a JSON file mapping a routing number to its bank's account lengths, used by both the reader and the gate;
  - `READING_MINUTES` (default 30).
- **No GPU needed:** `node node/deposit-replay.js --today 2026-12-08` replays the probes and development and writes `runs/11/replay/`.
- **The README's "Run the reader" section** now describes:
  - the deposit form and the rules;
  - the four routes;
  - what a deposit's record holds;
  - the environment variables;
  - the reader's JSON, with the three new keys.

## What a deposit's record holds

One folder per deposit, `data/deposits/<UTC time>-<8 hex>/`:

| File | Contents |
|---|---|
| `photo.jpg` or `photo.png` | The photo as read: the upload's own bytes, or the PNG of the turned pixels when its EXIF orientation was applied |
| `reading.json` | The reader's whole result except the crop images: fields, both bank readings, amounts, boxes, crop rectangles and replies, every reply, problems, timings, model, orientation |
| `deposit.json` | `id`, `status` (`accepted` or `held`), `time`, `adapter` (the model server's id, the adapter's path), `reading_id`, `photo`, `photo_turned_by_exif`, `submitted` (the seven values as typed, trimmed), `normalized` (account digits only, amount in cents, ISO date), `edits` (field, old, new), `flags` (code, field, words, `confirmed`), `form_start` (the starting values, why each empty field was empty, the read-only values), and `reader` (the reader's own decision and reasons) |

`data/deposits/index.jsonl` has one line per deposit: id, time, status, amount in cents, flag codes, fields edited and adapter. A refused submission writes nothing. `data/` is not committed.

## Notes and deviations

- **Flags raised when the reading is not usable.** When the whole-photo reply is not JSON, every field is empty and the only reading flag is `unusable_reading`. The amount, signature and number-line flags would each repeat "we could not read this check". The "changed" flags for the routing number, account number and amount still apply to what the customer typed.
- **"Neither amount could be read" is a flag** (`amount_not_read`). Decision 5 names amounts that differ, or only one read. Neither read is the same lack of support, and the amount typed would raise `amount_changed` anyway.
- **What "changed" compares against.** The routing number, account number and amount are flagged when the submitted value differs from the form's starting value. An empty starting value counts as "nothing was read", even where the reading had a number it could not stand behind (read two ways, or failing the reject rule).
- **The date parse is the reader's.** `isoDate` accepts years from 1900 to next year. So a date in 2028 is refused today as "not a real date". That is the existing parse, not the date window, which is out of this brief.
- **A routing number with spaces is an error.** Brief 10's rule allows spaces only in account numbers. The page uses a numeric keyboard for these fields.
- **Amounts in the form** are whole dollars or dollars and exactly two cents digits, up to twelve digits of dollars. `12.5` and `-1.00` are not amounts.
- **A reading makes one deposit,** and readings live in memory: restarting the Node.js server forgets them, and a customer then uploads again. Duplicate deposits of the same check are not handled, as the brief says.
- **`conclude`** is brief 10's code moved out of `readCheck` into its own function, unchanged, so that the replays run the same merge and rules. The pipeline tests and the recorded run both confirm it.
- **The page is two files:** `index.html` and `app.js`, so that the security policy can forbid inline script. There is still one page and no framework.
- **`HEAD /`** is answered like `GET /`.
- **No browser was available** to try the page. Its script is tested in a small DOM written for the tests, against the real server. QA 6 lists what to try by hand.

## Questions for the project owner

1. **Should a check with no payee or no date written on it be refused?** The gate requires both, so such a check can never be deposited as written:
   - on development, 7 standard checks (2 without a payee, 5 without a date) end refused even when the customer types everything the check says;
   - on the probes, 35 (21 and 14).

   A customer could type their own name or the day's date to get past it. If these checks should reach staff instead, an empty payee or date could become a flag ("This check has no date") rather than an error. The rest of the gate would not change.

## Files

- **New:**
  - the gate and the store: `node/deposit.js`, `node/store.js`;
  - the page's script: `node/public/app.js`;
  - the replay: `node/deposit-replay.js`;
  - tests: `node/test/deposit.test.js`, `node/test/fixtures/deposits.json`, `node/test/page.test.js`, `node/test/fake-dom.js`.
- **Changed:**
  - `node/pipeline.js`: `conclude`; EXIF orientation first; `model`, `orientation` and `micr_line_found` in the result;
  - `node/images.js`: `orient`;
  - `node/server.js`: the deposit routes, the store, security headers;
  - `node/public/index.html`: the deposit form;
  - tests: `node/test/server.test.js` (rewritten for the API), `node/test/pipeline.test.js` (three new keys);
  - `scripts/demo.sh`: log folder, ready line;
  - `README.md`; this report.
- **Not committed:**
  - under `runs/11/`: `replay/` (the probes and development, row by row and summarised), `live/` (the five exchanges), `live.log` and `demo/` (the servers' logs);
  - under `data/deposits/`: the five live deposits and the index.
