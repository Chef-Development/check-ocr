# Brief 11: the deposit portal

Run this in the session that built brief 10, or in a fresh one. Stop when the report is pushed. Nothing is trained and no set is rendered.

## Goal

The owner's requirement is that a deposit's details are correctly formatted and that discrepancies are highlighted. The users are customers depositing their own checks.

So turn the reader's page into a deposit form. The customer uploads a photo, the reader fills the form, the customer corrects it, and a rules gate decides what happens on submit. A format error blocks the submit until it is fixed. A discrepancy is highlighted, has to be confirmed, and holds the deposit for staff. The server keeps what the model read and what the customer submitted.

## Decisions already made

1. **The customer is not trusted.** Every rule runs on the server at submit; the browser only shows the result. A submission names a reading by its id, and the server judges it against the reading it stored itself, never against anything the client sends. Text read from a check is not trusted either: the page inserts it as text, never as HTML.
2. **The form.** Editable: routing number, account number, check number, amount (one field, dollars and cents), date, payee, memo. Shown beside it, read only: the payer's name and address, the bank's name, the photo with the model's boxes, and the three crops.
3. **A field is filled in only when the reading stands behind it.**
   - Routing and account: filled when both readings agree and the number passes the reject rule. Otherwise the field is empty and both readings are shown beside it.
   - Amount: filled when the figures and the words both parse and agree. Otherwise empty, with both shown.
   - The other fields: filled with what was read.
   - **An empty field always says why,** in plain words beside it, with what was read where that helps. For example: "We read this number two ways, 061893201 and 061893204. Type the one on your check." "The amount in numbers ($60.00) and in words (six dollars) do not match. Enter the check's amount." "We could not find the line of numbers at the bottom of this check." "We could not read the date." The server sends the reason with the form's starting values; the page does not work it out. Every reason a field can be empty for has a test.
4. **Errors block the submit.** The customer has to fix them:
   - routing number: brief 10's reject rule (nine digits, an assigned prefix, not all zeros, a correct check digit);
   - account number: brief 10's reject rule (digits only once spaces and dashes are dropped, 5 to 17 digits, the bank's own lengths where `accountLengths` lists the bank);
   - amount: missing, not an amount in dollars and cents, or zero;
   - date: missing or not a real date;
   - payee: empty;
   - check number: anything but digits, when given;
   - a flag the customer has not confirmed.
5. **Flags are highlighted, need the customer's confirmation one by one, and hold the deposit for staff:**
   - the figures and the words on the check were read as different amounts, or only one could be read;
   - no signature was found;
   - the two readings of the routing or account number differ, or no number line was found;
   - the routing number, account number or amount submitted differs from what was read, or was typed where nothing was read;
   - the reading as a whole was not usable.

   A change to the date, payee, memo or check number is recorded but is not a flag.
6. **A submission ends one of three ways:** refused with its errors (HTTP 422, nothing stored), `accepted` (no flag), or `held` (at least one flag).
7. **The record.** One folder per deposit under `data/deposits/`: the photo as read, the reading without its crop images, the values submitted, each edited field with its old and new value, the flags and their confirmations, the status, the time, and the adapter's id. Plus one index file, a line per deposit. `data/` is not committed. The company replaces this store with its own.
8. **The API.** `POST /api/read` stores the reading and also returns its id and the form's starting values. `POST /api/validate` returns the errors and flags for a set of values without storing anything; the page calls it as the customer types. `POST /api/submit` runs the same function and stores the deposit. An unknown or expired reading id is refused. One function decides, in one module, used by both routes.
9. **A photo's EXIF orientation is applied before anything else** (report 10's question 2), so a phone photo is read the way the customer saw it. The turned pixels are what is stored, shown and sent to the model, as PNG. A photo with no orientation tag still goes as it came.
10. **A check with no number line is not rejected here** (report 10's question 1). Its routing and account fields are empty, the customer types them, the format rules apply, and the deposit is held. The reader's own `reject` outcome stays as it is for a caller with no person in the loop.
11. **The page** is one page with no framework, usable on a phone-width screen. Errors appear in red under their field and the submit button stays off. Flags appear in amber with a confirmation box each. Everything is in plain words a customer understands. The file input takes JPEG and PNG and offers the camera on a phone.
12. **Not in this brief:** logins and customer identity, duplicate deposits, HEIC photos, the input checks for blurred photos, the date window, and batching.

## Rules

- Same as brief 10: the repo's `.venv`, `HSA_ENABLE_DXG_DETECTION=1`, nothing committed from `data/`, `models/` or `runs/`, no `node_modules`, no new dependency.
- Read the development and probe sets and the development manifest only.

## QA

1. **The deciding function, case by case.** A table of cases in a fixture: every error, every flag, a clean deposit, an edit to each field, a confirmation for a flag that is not there (ignored), a missing confirmation (refused), amounts that disagree resolved each way, and the per-bank lengths.
2. **The API, with the fake model server.** A refused submission stores nothing. A held one and an accepted one are stored with the right record. A reading the client makes up is ignored. An unknown reading id is refused. Extra fields are dropped. A check whose text holds HTML shows as text.
3. **The 1,000 probes, without the GPU.** Feed report 08's recorded mode D replies for the probes through the same merge and rules the pipeline uses. Play a customer who submits the form as filled, types the figures where the amount is empty, and confirms every flag. Every one of the 1,000 must end `held`. Report how many do.
4. **The 180 development checks, without the GPU if brief 10's run saved what is needed,** otherwise through the running reader. Play two customers and report, for each, how many deposits end refused, held and accepted:
   - one who submits the form as filled and confirms every flag. No accepted deposit may have a wrong routing number, account number or amount;
   - one who types the label's values wherever the form is wrong or empty. This gives how often a customer has to fix each field, and how many deposits staff would see.
5. **Live.** Start both servers and take four development photos through read, validate and submit: one clean, one with amounts that disagree, one blurred, one on plain paper. Put one full exchange in the report.
6. **A walk-through list** of about eight things for the owner to try on the page by hand, in the report.

## Output

Write `reports/11-deposit-portal.md` once, when everything is finished: what was built, the QA results above, how to run it, what a deposit's record holds, and questions for the project owner only if a decision is needed. Update "Run the reader" in the README.

Commit the code, tests, fixtures and the report to `main`, push, and stop.
