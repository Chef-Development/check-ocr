import test from 'node:test';
import assert from 'node:assert/strict';
import { createReader, SCHEMAS } from '../pipeline.js';
import { READING } from '../geometry.js';
import { fakeModel, answers, photo, pixel, GOOD, UPRIGHT, UPSIDE_DOWN } from './fake-model.js';

const tasks = (requests) => requests.map((r) => r.task);
const read = async (t, overrides, options) => {
  const { url, requests } = await fakeModel(t, answers(overrides));
  const result = await createReader({ modelUrl: url })(await photo(), options);
  return { result, requests };
};

test('an upright photo: whole photo, locate, three crops, and a pass', async (t) => {
  const { result, requests } = await read(t);
  assert.deepEqual(tasks(requests), ['full', 'locate', 'micr_crop', 'amount_numeric_crop', 'amount_written_crop']);
  assert.equal(result.decision, 'pass');
  assert.deepEqual(result.reasons, []);
  assert.deepEqual(result.fields, GOOD);
  assert.equal(result.turned, false);
  assert.equal(result.micr_line_found, true);
  assert.equal(result.model, 'stub-model');
  assert.deepEqual(result.orientation, { exif: null, applied: false });
  assert.equal(result.bank.served_from, 'crop');
  assert.deepEqual(Object.keys(result.timings_ms).sort(),
    ['amount_numeric_crop', 'amount_written_crop', 'cut', 'decode', 'full', 'locate', 'micr_crop', 'total']);
});

test('each request carries its prompt, token limit and schema; the photo goes as it came, crops as PNG', async (t) => {
  const image = await photo();
  const { url, requests } = await fakeModel(t, answers());
  await createReader({ modelUrl: url })(image);
  for (const { task, request, image: sent } of requests) {
    assert.equal(request.model, 'stub-model');
    assert.equal(request.temperature, 0);
    assert.equal(request.max_tokens, READING.max_tokens[task]);
    assert.deepEqual(request.response_format.json_schema.schema, SCHEMAS[task]);
    if (task === 'full' || task === 'locate') assert.equal(sent, `data:image/jpeg;base64,${image.toString('base64')}`);
    else assert.match(sent, /^data:image\/png;base64,/);
  }
});

test('a crop is cut where the box says and scaled as Python scales it', async (t) => {
  const { requests, result } = await read(t);
  const micr = requests.find((r) => r.task === 'micr_crop');
  const { width, height } = await pixel(micr.image, 0, 0);
  assert.deepEqual([width, height], result.crops.micr_crop.size);
  // The box is 480 x 15 pixels at (60, 255); the reading margins add 8.25 on each side and 5.25 above and below.
  assert.deepEqual(result.crops.micr_crop.rect, [51.75, 249.75, 548.25, 275.25]);
});

test('an upside-down photo is turned once and read again from the start', async (t) => {
  const { result, requests } = await read(t, {
    locate: (nth) => JSON.stringify(nth === 1 ? UPSIDE_DOWN : UPRIGHT),
    full: (nth) => JSON.stringify(nth === 1 ? { ...GOOD, payee: 'read upside down' } : GOOD),
  });
  assert.deepEqual(tasks(requests),
    ['full', 'locate', 'full', 'locate', 'micr_crop', 'amount_numeric_crop', 'amount_written_crop']);
  assert.equal(result.turned, true);
  assert.equal(result.turn_rule, 'micr');
  assert.equal(result.fields.payee, 'Ann Lee');   // the turned photo's reading is served
  // The turned photo goes as PNG, with the red corner now bottom right.
  const second = requests[2].image;
  assert.match(second, /^data:image\/png;base64,/);
  assert.deepEqual((await pixel(second, 599, 299)).rgb.map((v) => v > 200), [true, false, false]);
  assert.deepEqual((await pixel(second, 0, 0)).rgb, [255, 255, 255]);
  // Crops are cut from the turned photo.
  const crop = requests.find((r) => r.task === 'micr_crop').image;
  assert.match(crop, /^data:image\/png/);
  assert.deepEqual(result.boxes.photo, UPSIDE_DOWN);
  assert.deepEqual(result.boxes.turned, UPRIGHT);
  assert.ok(result.timings_ms.turn >= 0 && result.timings_ms.full_turned >= 0 && result.timings_ms.locate_turned >= 0);
});

test('a photo still upside down after turning is not turned again', async (t) => {
  const { result, requests } = await read(t, { locate: JSON.stringify(UPSIDE_DOWN) });
  assert.equal(tasks(requests).filter((x) => x === 'full').length, 2);
  assert.equal(result.turned, true);
});

test('a missing box falls back to the whole-photo reading', async (t) => {
  const { result, requests } = await read(t, {
    locate: JSON.stringify({ ...UPRIGHT, amount_numeric: null }),
    full: JSON.stringify({ ...GOOD, amount_numeric: '$125.00' }),
  });
  assert.deepEqual(tasks(requests), ['full', 'locate', 'micr_crop', 'amount_written_crop']);
  assert.equal(result.fields.amount_numeric, '$125.00');
  assert.equal(result.kept.amount_numeric, 'no box');
  assert.equal(result.crops.amount_numeric_crop.size, null);
  assert.equal(result.decision, 'pass');
});

test('an invalid or null crop reply keeps the whole-photo reading', async (t) => {
  const { result } = await read(t, {
    amount_numeric_crop: 'the amount is 125',
    amount_written_crop: JSON.stringify({ amount_written: null }),
  });
  assert.equal(result.kept.amount_numeric, 'crop reading invalid');
  assert.equal(result.kept.amount_written, 'crop reading null');
  assert.equal(result.fields.amount_numeric, GOOD.amount_numeric);
  assert.ok(result.problems.includes('the figures crop reply is not a JSON object'));
});

test('a whole-photo reply that is not JSON goes to review and does not crash', async (t) => {
  const { result } = await read(t, { full: '{"routing_number": "0110' });
  assert.equal(result.decision, 'review', 'nothing was read, so nothing is rejected');
  assert.equal(result.whole_reading_valid, false);
  assert.equal(result.fields.payee, null);
  assert.deepEqual(result.reasons.map((r) => r.code), ['routing check', 'routing_number readings differ',
    'account_number readings differ', 'amount does not parse', 'date', 'payee', 'signature']);
  assert.ok(result.problems.includes('the whole-photo reply is not a JSON object'));
});

test('a locate reply that is not JSON: no crops, and no MICR line means review', async (t) => {
  const { result, requests } = await read(t, { locate: 'micr_line: bottom' });
  assert.deepEqual(tasks(requests), ['full', 'locate']);
  assert.equal(result.decision, 'review');
  assert.equal(result.locate_valid, false);
  assert.equal(result.micr_line_found, false);
  assert.deepEqual(result.reasons.map((r) => r.code), ['no MICR line', 'routing_number readings differ',
    'account_number readings differ']);
});

test('values of the wrong type are served as null and the decision reads them the same way', async (t) => {
  const { result } = await read(t, { full: JSON.stringify({ ...GOOD, payee: 42, signature_present: 'yes' }) });
  assert.equal(result.fields.payee, null);
  assert.equal(result.fields.signature_present, null);
  assert.deepEqual(result.reasons.map((r) => r.code), ['payee', 'signature']);
});

// Decision 5, through the pipeline.
const micr = (routing, account = GOOD.account_number, check = GOOD.check_number) =>
  JSON.stringify({ routing_number: routing, account_number: account, check_number: check });
const whole = (routing, account = GOOD.account_number, check = GOOD.check_number) =>
  JSON.stringify({ ...GOOD, routing_number: routing, account_number: account, check_number: check });

test('decision 5: only the whole-photo routing passes its check digit, so its three numbers are served', async (t) => {
  const { result } = await read(t, { full: whole('011000015', '12345678', '1001'), micr_crop: micr('011000016', '72345678', '7001') });
  assert.deepEqual([result.fields.routing_number, result.fields.account_number, result.fields.check_number],
    ['011000015', '12345678', '1001']);
  assert.equal(result.bank.served_from, 'whole');
  assert.deepEqual(result.bank.before_rule, { routing_number: '011000016', account_number: '72345678', check_number: '7001' });
  assert.equal(result.decision, 'review');
  assert.deepEqual(result.reasons.map((r) => r.code), ['routing_number readings differ', 'account_number readings differ']);
});

test('decision 5: only the crop routing passes, so the crop is served (as without the rule)', async (t) => {
  const { result } = await read(t, { full: whole('011000016', '1234567'), micr_crop: micr('011000015') });
  assert.equal(result.fields.routing_number, '011000015');
  assert.equal(result.fields.account_number, '12345678');
  assert.equal(result.bank.served_from, 'crop');
  assert.equal(result.decision, 'review');
});

test('decision 5: both or neither passing, the crop is served', async (t) => {
  for (const [w, c, decision] of [['011000015', '021000021', 'review'], ['011000016', '011000017', 'reject']]) {
    const { result } = await read(t, { full: whole(w), micr_crop: micr(c) });
    assert.equal(result.fields.routing_number, c);
    assert.equal(result.bank.served_from, 'crop');
    assert.equal(result.bank.before_rule, null);
    assert.equal(result.decision, decision);
  }
});

// Decision 9, through the pipeline.
test('decision 9: a served routing number that cannot be real is rejected, with its reasons', async (t) => {
  const { result } = await read(t, { full: whole('011000016'), micr_crop: micr('011000016') });
  assert.equal(result.decision, 'reject');
  assert.deepEqual(result.reasons.map((r) => r.code), ['routing number check digit']);
  assert.match(result.reasons[0].text, /check digit/);
  assert.deepEqual(result.review_reasons.map((r) => r.code), ['routing check']);
});

test('decision 9: a short account number is rejected; differing readings alone are reviewed', async (t) => {
  const { result } = await read(t, { full: whole(GOOD.routing_number, '1234'), micr_crop: micr(GOOD.routing_number, '1234') });
  assert.equal(result.decision, 'reject');
  assert.deepEqual(result.reasons.map((r) => r.code), ['account number too short']);
  const { result: differ } = await read(t, { micr_crop: micr(GOOD.routing_number, '87654321') });
  assert.equal(differ.decision, 'review');
  assert.deepEqual(differ.reasons.map((r) => r.code), ['account_number readings differ']);
});

test('decision 9: no number line (plain paper) is rejected', async (t) => {
  const { result } = await read(t, {
    full: whole(null, null, null), locate: JSON.stringify({ ...UPRIGHT, micr_line: null }),
  });
  assert.equal(result.decision, 'reject');
  assert.deepEqual(result.reasons.map((r) => r.code), ['routing number missing', 'account number missing']);
  assert.equal(result.review_reasons[0].code, 'no MICR line');
});

test('decision 9: the bank account lengths a caller passes', async (t) => {
  const { url } = await fakeModel(t, answers());
  const readCheck = createReader({ modelUrl: url, accountLengths: { [GOOD.routing_number]: [10] } });
  const result = await readCheck(await photo());
  assert.equal(result.decision, 'reject');
  assert.deepEqual(result.reasons.map((r) => r.code), ['account number length not used by this bank']);
  assert.equal((await readCheck(await photo(), { accountLengths: {} })).decision, 'pass');
});

test('decision 5: readings that agree change nothing', async (t) => {
  const { result } = await read(t);
  assert.equal(result.bank.routing_number.agree, true);
  assert.equal(result.bank.rule, null);
});

test('crops are returned for the page only when asked', async (t) => {
  const { result } = await read(t, {}, { crops: true });
  assert.match(result.crops.amount_written_crop.image, /^data:image\/png;base64,/);
  const { result: plain } = await read(t);
  assert.equal(plain.crops.amount_written_crop.image, undefined);
});

test('a photo that is not an image is refused before the model is asked', async (t) => {
  const { url, requests } = await fakeModel(t, answers());
  const readCheck = createReader({ modelUrl: url });
  await assert.rejects(readCheck(Buffer.from('hello')), { status: 400 });
  await assert.rejects(readCheck(Buffer.from([0xff, 0xd8, 0xff, 0x00, 1, 2, 3])), { status: 400 });
  assert.equal(requests.length, 0);
});
