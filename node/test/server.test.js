import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import { mkdtemp, readdir, readFile, rm } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import sharp from 'sharp';
import { createReader } from '../pipeline.js';
import { createApp } from '../server.js';
import { EDITABLE } from '../deposit.js';
import { fakeModel, answers, photo, pixel, listen, GOOD } from './fake-model.js';

const TODAY = new Date('2026-12-08T12:00:00Z');

async function setup(t, reply = answers(), { timeoutMs, ...options } = {}) {
  const { url: modelUrl, requests } = await fakeModel(t, reply);
  const depositsDir = await mkdtemp(path.join(tmpdir(), 'deposits-'));
  const app = createApp(createReader({ modelUrl, timeoutMs }), { depositsDir, today: () => TODAY, ...options });
  const url = await listen(app);
  t.after(async () => {
    app.closeAllConnections();
    app.close();
    await rm(depositsDir, { recursive: true, force: true });
  });
  return { url, requests, depositsDir };
}

const readPhoto = async (url, bytes) => {
  const res = await fetch(`${url}/api/read`, { method: 'POST', headers: { 'content-type': 'image/jpeg' }, body: bytes ?? await photo() });
  return { status: res.status, body: await res.json() };
};
const postJson = async (url, route, body) => {
  const res = await fetch(`${url}${route}`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) });
  return { status: res.status, body: await res.json() };
};
const deposits = async (dir) => (await readdir(dir)).filter((n) => !n.startsWith('.') && n !== 'index.jsonl');
const index = async (dir) => (existsSync(path.join(dir, 'index.jsonl'))
  ? (await readFile(path.join(dir, 'index.jsonl'), 'utf8')).trim().split('\n').map((l) => JSON.parse(l)) : []);
const allFlags = (check) => check.flags.map((f) => f.code);

// ------------------------------------------------------------------ reading

test('read: the photo as the body gives the reading, its id and the form with its starting values', async (t) => {
  const { url } = await setup(t);
  const { status, body } = await readPhoto(url);
  assert.equal(status, 200);
  assert.match(body.reading_id, /^[0-9a-f-]{36}$/);
  assert.ok(Date.parse(body.expires) > Date.now());
  assert.deepEqual(body.form.values, {
    routing_number: GOOD.routing_number, account_number: GOOD.account_number, check_number: GOOD.check_number,
    amount: '125.00', date: '2026-12-01', payee: GOOD.payee, memo: '',
  });
  assert.deepEqual(Object.keys(body.form.empty), ['memo']);
  assert.equal(body.form.empty.memo.code, 'not_read');
  assert.deepEqual(body.form.shown, { payer_name: 'Bo Diaz', payer_address: null, bank_name: 'First Bank' });
  assert.deepEqual(body.check, { status: 'accepted', errors: [], flags: [], edits: [] });
  assert.equal(body.reading.decision, 'pass');
  assert.equal(body.reading.model, 'stub-model');
  assert.equal(body.reading.photo, undefined);
  assert.match(body.reading.crops.micr_crop.image, /^data:image\/png;base64,/);
  const page = await fetch(url);
  assert.equal(page.headers.get('content-type'), 'text/html; charset=utf-8');
});

test('read: a photo sent as a data URL in JSON', async (t) => {
  const { url, requests } = await setup(t);
  const image = `data:image/jpeg;base64,${(await photo()).toString('base64')}`;
  const res = await fetch(`${url}/api/read`, { method: 'POST', body: JSON.stringify({ image }) });
  assert.equal(res.status, 200);
  assert.equal(requests[0].image, image);
});

test('read: requests that are not an image are refused before the model is asked', async (t) => {
  const { url, requests } = await setup(t);
  const post = (body, type) => fetch(`${url}/api/read`, { method: 'POST', headers: type ? { 'content-type': type } : {}, body });
  assert.equal((await post(JSON.stringify({ image: 'hello' }))).status, 400);
  assert.equal((await post('not json')).status, 400);
  assert.equal((await post('GIF89a....', 'image/gif')).status, 400);
  assert.equal((await post(Buffer.alloc(21 * 1024 * 1024), 'image/jpeg')).status, 413);
  assert.equal((await fetch(`${url}/nope`)).status, 404);
  assert.equal(requests.length, 0);
});

test('read: a failing model server is a 502', async (t) => {
  const model = http.createServer((req, res) => {
    if (req.url === '/v1/models') return res.end(JSON.stringify({ data: [{ id: 'stub-model' }] }));
    res.writeHead(500);
    res.end('{"error": {"message": "boom"}}');
  });
  const modelUrl = `${await listen(model)}/v1`;
  const app = createApp(createReader({ modelUrl }));
  const url = await listen(app);
  t.after(() => { model.close(); app.close(); });
  const { status, body } = await readPhoto(url);
  assert.equal(status, 502);
  assert.match(body.error, /answered 500/);
});

test('read: a hung model server times out', async (t) => {
  const { url } = await setup(t, () => new Promise(() => {}), { timeoutMs: 200 });
  const { status, body } = await readPhoto(url);
  assert.equal(status, 502);
  assert.match(body.error, /timed out/);
});

test('read: a phone photo’s EXIF orientation is applied before anything else', async (t) => {
  const { url, requests } = await setup(t);
  // The upright 600 x 300 photo stored sideways, with the tag that says to turn it 90 degrees clockwise.
  const sideways = await sharp(await photo()).rotate(270).jpeg({ quality: 95 }).withMetadata({ orientation: 6 }).toBuffer();
  assert.equal((await sharp(sideways).metadata()).width, 300);
  const { status, body } = await readPhoto(url, sideways);
  assert.equal(status, 200);
  assert.deepEqual(body.reading.orientation, { exif: 6, applied: true });
  assert.deepEqual(body.reading.image_size, [600, 300]);
  const sent = await pixel(requests[0].image, 5, 5);
  assert.match(requests[0].image, /^data:image\/png;base64,/);
  assert.deepEqual([sent.width, sent.height], [600, 300]);
  assert.ok(sent.rgb[0] > 200 && sent.rgb[1] < 60, `the red corner is top left: ${sent.rgb}`);
  const shown = await fetch(`${url}/api/readings/${body.reading_id}/photo`);
  assert.equal(shown.headers.get('content-type'), 'image/png');
  assert.deepEqual([(await sharp(Buffer.from(await shown.arrayBuffer())).metadata()).width], [600]);
});

test('read: a photo with no orientation tag goes to the model as it came', async (t) => {
  const { url, requests } = await setup(t);
  const bytes = await photo();
  const { body } = await readPhoto(url, bytes);
  assert.deepEqual(body.reading.orientation, { exif: null, applied: false });
  assert.equal(requests[0].image, `data:image/jpeg;base64,${bytes.toString('base64')}`);
  const shown = await fetch(`${url}/api/readings/${body.reading_id}/photo`);
  assert.equal(shown.headers.get('content-type'), 'image/jpeg');
  assert.ok(Buffer.from(await shown.arrayBuffer()).equals(bytes));
});

// ------------------------------------------------------------------ validate and submit

test('validate: errors and flags as the customer types, and nothing is stored', async (t) => {
  const { url, depositsDir } = await setup(t);
  const { body: read } = await readPhoto(url);
  const { status, body } = await postJson(url, '/api/validate', {
    reading_id: read.reading_id, values: { ...read.form.values, amount: '12.5', payee: '' }, confirmations: [],
  });
  assert.equal(status, 200);
  assert.equal(body.status, 'refused');
  assert.deepEqual(body.errors.map((e) => `${e.field}:${e.code}`),
    ['amount:amount_not_an_amount', 'payee:payee_missing', 'amount:flag_not_confirmed']);
  assert.deepEqual(allFlags(body), ['amount_changed']);
  assert.deepEqual(await deposits(depositsDir), []);
  assert.deepEqual(await index(depositsDir), []);
});

test('submit: a refused submission is a 422 with its errors, and stores nothing', async (t) => {
  const { url, depositsDir } = await setup(t);
  const { body: read } = await readPhoto(url);
  const { status, body } = await postJson(url, '/api/submit', {
    reading_id: read.reading_id, values: { ...read.form.values, routing_number: '011000016' }, confirmations: ['routing_number_changed'],
  });
  assert.equal(status, 422);
  assert.equal(body.status, 'refused');
  assert.deepEqual(body.errors.map((e) => e.code), ['routing_number_check_digit']);
  assert.deepEqual(await readdir(depositsDir), []);
  // The reading is still there: the customer fixes the error and submits again.
  const again = await postJson(url, '/api/submit', { reading_id: read.reading_id, values: read.form.values, confirmations: [] });
  assert.equal(again.status, 201);
});

test('submit: an accepted deposit is stored with its record, once', async (t) => {
  const { url, depositsDir } = await setup(t);
  const bytes = await photo();
  const { body: read } = await readPhoto(url, bytes);
  const values = { ...read.form.values, memo: 'rent' };
  const { status, body } = await postJson(url, '/api/submit', { reading_id: read.reading_id, values, confirmations: [] });
  assert.equal(status, 201);
  assert.equal(body.status, 'accepted');
  assert.deepEqual(body.edits, [{ field: 'memo', old: '', new: 'rent' }]);

  const [folder] = await deposits(depositsDir);
  assert.equal(folder, body.deposit_id);
  const dir = path.join(depositsDir, folder);
  assert.deepEqual((await readdir(dir)).sort(), ['deposit.json', 'photo.jpg', 'reading.json']);
  assert.ok((await readFile(path.join(dir, 'photo.jpg'))).equals(bytes), 'the photo as read');
  const record = JSON.parse(await readFile(path.join(dir, 'deposit.json'), 'utf8'));
  assert.equal(record.status, 'accepted');
  assert.equal(record.adapter, 'stub-model');
  assert.equal(record.reading_id, read.reading_id);
  assert.ok(Date.parse(record.time));
  assert.deepEqual(record.submitted, values);
  assert.equal(record.normalized.amount_cents, 12500);
  assert.deepEqual(record.edits, [{ field: 'memo', old: '', new: 'rent' }]);
  assert.deepEqual(record.flags, []);
  assert.deepEqual(record.form_start, read.form);
  const reading = JSON.parse(await readFile(path.join(dir, 'reading.json'), 'utf8'));
  assert.deepEqual(reading.fields, GOOD);
  for (const c of Object.values(reading.crops)) {
    assert.equal(c.image, undefined, 'the crop images are not kept');
    assert.ok(c.reply);
  }
  assert.deepEqual((await index(depositsDir)).map(({ id, status: s, amount_cents: a, flags, edited }) => ({ id, s, a, flags, edited })),
    [{ id: folder, s: 'accepted', a: 12500, flags: [], edited: ['memo'] }]);

  // One reading makes one deposit.
  const again = await postJson(url, '/api/submit', { reading_id: read.reading_id, values, confirmations: [] });
  assert.equal(again.status, 404);
  assert.equal((await deposits(depositsDir)).length, 1);
});

test('submit: a held deposit is stored with its flags, their confirmations and the edits', async (t) => {
  const { url, depositsDir } = await setup(t, answers({
    amount_written_crop: JSON.stringify({ amount_written: 'One hundred fifty-two and 00/100' }),
    full: JSON.stringify({ ...GOOD, signature_present: false }),
  }));
  const { body: read } = await readPhoto(url);
  assert.equal(read.form.values.amount, '');
  assert.equal(read.form.empty.amount.text,
    'The amount in numbers ($125.00) and in words (One hundred fifty-two and 00/100) do not match. Enter the check’s amount.');
  assert.deepEqual(allFlags(read.check), ['amounts_disagree', 'no_signature']);
  const values = { ...read.form.values, amount: '152.00' };
  const first = await postJson(url, '/api/validate', { reading_id: read.reading_id, values, confirmations: [] });
  const confirmations = allFlags(first.body);
  assert.deepEqual(confirmations, ['amounts_disagree', 'no_signature', 'amount_changed']);

  const missing = await postJson(url, '/api/submit', { reading_id: read.reading_id, values, confirmations: confirmations.slice(0, 2) });
  assert.equal(missing.status, 422);
  assert.deepEqual(missing.body.errors.map((e) => e.flag), ['amount_changed']);
  assert.deepEqual(await readdir(depositsDir), []);

  const { status, body } = await postJson(url, '/api/submit', { reading_id: read.reading_id, values, confirmations });
  assert.equal(status, 201);
  assert.equal(body.status, 'held');
  const record = JSON.parse(await readFile(path.join(depositsDir, body.deposit_id, 'deposit.json'), 'utf8'));
  assert.equal(record.status, 'held');
  assert.deepEqual(record.flags.map((f) => [f.code, f.confirmed]),
    [['amounts_disagree', true], ['no_signature', true], ['amount_changed', true]]);
  assert.deepEqual(record.edits, [{ field: 'amount', old: '', new: '152.00' }]);
  assert.equal(record.normalized.amount_cents, 15200);
  assert.deepEqual((await index(depositsDir)).map((l) => [l.status, l.flags]), [['held', confirmations]]);
});

test('submit: a reading the client makes up is ignored; the server judges its own', async (t) => {
  const { url, depositsDir } = await setup(t, answers({ full: JSON.stringify({ ...GOOD, signature_present: false }) }));
  const { body: read } = await readPhoto(url);
  const made = {
    reading_id: read.reading_id,
    values: read.form.values,
    confirmations: [],
    reading: { fields: GOOD, whole_reading_valid: true, micr_line_found: true },
    form: { values: { ...read.form.values }, empty: {} },
    check: { status: 'accepted', errors: [], flags: [] },
    status: 'accepted',
    flags: [],
  };
  const v = await postJson(url, '/api/validate', made);
  assert.equal(v.body.status, 'refused');
  assert.deepEqual(v.body.errors.map((e) => e.flag), ['no_signature']);
  const s = await postJson(url, '/api/submit', { ...made, confirmations: ['no_signature'] });
  assert.equal(s.status, 201);
  assert.equal(s.body.status, 'held');
  const record = JSON.parse(await readFile(path.join(depositsDir, s.body.deposit_id, 'deposit.json'), 'utf8'));
  assert.equal(record.reader.decision, 'review');
});

test('submit: extra fields are dropped', async (t) => {
  const { url, depositsDir } = await setup(t);
  const { body: read } = await readPhoto(url);
  const { status, body } = await postJson(url, '/api/submit', {
    reading_id: read.reading_id,
    values: { ...read.form.values, payer_name: 'Mallory', signature_present: true, bank_name: '<b>x</b>', __proto__: { a: 1 } },
    confirmations: [],
    deposit_id: 'chosen-by-client',
    time: '1999-01-01T00:00:00Z',
    adapter: 'client-adapter',
  });
  assert.equal(status, 201);
  assert.notEqual(body.deposit_id, 'chosen-by-client');
  const raw = await readFile(path.join(depositsDir, body.deposit_id, 'deposit.json'), 'utf8');
  const record = JSON.parse(raw);
  assert.deepEqual(Object.keys(record.submitted), EDITABLE);
  assert.equal(record.adapter, 'stub-model');
  assert.notEqual(record.time, '1999-01-01T00:00:00Z');
  for (const word of ['Mallory', 'client-adapter', 'chosen-by-client', '<b>x</b>']) assert.ok(!raw.includes(word), word);
});

test('validate and submit: an unknown or expired reading id is refused', async (t) => {
  const { url, depositsDir } = await setup(t, answers(), { readingTtlMs: 300 });
  const { body: read } = await readPhoto(url);
  const ask = (route, id) => postJson(url, route, { reading_id: id, values: read.form.values, confirmations: [] });
  for (const route of ['/api/validate', '/api/submit']) {
    for (const id of ['00000000-0000-0000-0000-000000000000', 'nonsense', undefined, 12]) {
      const { status, body } = await ask(route, id);
      assert.equal(status, 404, `${route} ${id}`);
      assert.equal(body.code, 'reading_unknown');
    }
  }
  assert.equal((await ask('/api/validate', read.reading_id)).status, 200);
  await new Promise((r) => setTimeout(r, 350));
  assert.equal((await ask('/api/validate', read.reading_id)).status, 404);
  assert.equal((await ask('/api/submit', read.reading_id)).status, 404);
  assert.equal((await fetch(`${url}/api/readings/${read.reading_id}/photo`)).status, 404);
  assert.deepEqual(await readdir(depositsDir), []);
});

test('validate and submit: a body that is not JSON, or too large, is refused', async (t) => {
  const { url } = await setup(t);
  const post = (body) => fetch(`${url}/api/validate`, { method: 'POST', body });
  assert.equal((await post('not json')).status, 400);
  assert.equal((await post(JSON.stringify({ reading_id: 'x', values: { memo: 'a'.repeat(70_000) } }))).status, 413);
});

test('a check whose text holds HTML: the API gives it back as text, and the page only inserts text', async (t) => {
  const evil = '<img src=x onerror="alert(1)">';
  const { url } = await setup(t, answers({
    full: JSON.stringify({ ...GOOD, payee: evil, memo: '<script>alert(2)</script>', payer_name: '<b>Bo</b>', date: '<i>1/1</i>' }),
  }));
  const { body } = await readPhoto(url);
  assert.equal(body.form.values.payee, evil);
  assert.equal(body.form.values.memo, '<script>alert(2)</script>');
  assert.equal(body.form.shown.payer_name, '<b>Bo</b>');
  assert.equal(body.form.empty.date.text, 'We read the date as “<i>1/1</i>”, which is not a real date. Enter the date written on the check.');

  // The page runs only its own script file, and that script never parses text as HTML.
  const page = await fetch(url);
  const csp = page.headers.get('content-security-policy');
  assert.match(csp, /script-src 'self'(;|$)/);
  assert.equal(page.headers.get('x-content-type-options'), 'nosniff');
  const html = await page.text();
  assert.deepEqual([...html.matchAll(/<script\b[^>]*>/g)].map((m) => m[0]), ['<script src="/app.js">']);
  assert.ok(html.includes('<script src="/app.js"></script>'), 'the script tag is empty');
  const app = await (await fetch(`${url}/app.js`)).text();
  for (const sink of ['innerHTML', 'outerHTML', 'insertAdjacentHTML', 'document.write', 'eval(', 'new Function', 'srcdoc', 'DOMParser', 'createContextualFragment']) {
    assert.ok(!app.includes(sink), `app.js uses ${sink}`);
  }
  assert.ok(app.includes('textContent'));
  const read = await fetch(`${url}/api/read`, { method: 'POST', headers: { 'content-type': 'image/jpeg' }, body: await photo() });
  assert.equal(read.headers.get('content-type'), 'application/json');
});
