// The page's script (public/app.js) against the real server and the fake model server, in a small fake
// DOM: upload, the form as the server fills it, typing, confirming each flag, and submitting.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, readdir, rm } from 'node:fs/promises';
import { readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { createReader } from '../pipeline.js';
import { createApp } from '../server.js';
import { fakeModel, answers, photo, listen, GOOD } from './fake-model.js';
import { loadPage } from './fake-dom.js';

async function until(check, what, ms = 3000) {
  const end = Date.now() + ms;
  while (Date.now() < end) {
    if (check()) return;
    await new Promise((r) => setTimeout(r, 20));
  }
  assert.fail(`timed out waiting for ${what}`);
}

async function page(t, reply) {
  const { url: modelUrl } = await fakeModel(t, reply);
  const depositsDir = await mkdtemp(path.join(tmpdir(), 'deposits-'));
  const app = createApp(createReader({ modelUrl }), { depositsDir, today: () => new Date('2026-12-08T12:00:00Z') });
  const origin = await listen(app);
  t.after(async () => {
    app.closeAllConnections();
    app.close();
    await rm(depositsDir, { recursive: true, force: true });
  });
  const p = loadPage(origin);
  const choose = async () => {
    const input = p.$('file');
    input.files = [new Blob([await photo()], { type: 'image/jpeg' })];
    input.dispatch('change');
    await until(() => !p.$('deposit').hidden || p.$('status').className === 'bad', 'the form');
  };
  const type = (name, value) => {
    p.$(`in-${name}`).value = value;
    p.$(`in-${name}`).dispatch('input');
  };
  const settle = async () => {
    await new Promise((r) => setTimeout(r, 400));   // the 250 ms pause before validating, and the answer
  };
  const ticks = () => p.root.querySelectorAll('.flag').flatMap((f) => f.querySelectorAll('input'));
  return { ...p, depositsDir, choose, type, settle, ticks };
}

test('page: every element the script uses by id is in the page', () => {
  const html = readFileSync(new URL('../public/index.html', import.meta.url), 'utf8');
  const app = readFileSync(new URL('../public/app.js', import.meta.url), 'utf8');
  const ids = new Set([...html.matchAll(/id="([^"]+)"/g)].map((m) => m[1]));
  for (const [, id] of app.matchAll(/\$\('([a-z-]+)'\)/g)) assert.ok(ids.has(id), id);
  assert.match(html, /accept="image\/jpeg,image\/png" capture="environment"/);
  assert.match(html, /name="viewport" content="width=device-width, initial-scale=1"/);
});

test('page: a clean check is filled in, submitted, and accepted', async (t) => {
  const p = await page(t, answers({ full: JSON.stringify({ ...GOOD, memo: 'rent' }) }));
  await p.choose();
  assert.equal(p.$('in-routing_number').value, GOOD.routing_number);
  assert.equal(p.$('in-amount').value, '125.00');
  assert.equal(p.$('in-date').value, '2026-12-01');
  assert.equal(p.$('in-date').type, 'date');
  assert.equal(p.$('why-amount').hidden, true);
  await p.settle();
  assert.equal(p.$('submit').disabled, false);
  assert.equal(p.$('todo').textContent, 'Ready to submit.');
  p.$('form').dispatch('submit');
  await until(() => !p.$('done').hidden, 'the result');
  assert.match(p.$('done').textContent, /^Deposit accepted/);
  assert.equal(p.$('done').className, 'card accepted');
  assert.equal((await readdir(p.depositsDir)).length, 2);   // the folder and the index
});

test('page: an empty field says why, an error is red and blocks the submit, a flag needs its box ticked', async (t) => {
  const evil = '<img src=x onerror="alert(1)">';
  const p = await page(t, answers({
    full: JSON.stringify({ ...GOOD, payee: evil, payer_name: '<b>Bo</b>', memo: 'rent' }),
    amount_written_crop: JSON.stringify({ amount_written: 'One hundred fifty-two and 00/100' }),
  }));
  await p.choose();
  // Text read from the check is text.
  assert.equal(p.$('in-payee').value, evil);
  assert.ok(p.$('shown').textContent.includes('<b>Bo</b>'));
  // The amount is empty, and says why.
  assert.equal(p.$('in-amount').value, '');
  assert.equal(p.$('why-amount').hidden, false);
  assert.equal(p.$('why-amount').textContent,
    'The amount in numbers ($125.00) and in words (One hundred fifty-two and 00/100) do not match. Enter the check’s amount.');
  await p.settle();
  assert.equal(p.$('err-amount').textContent, 'Enter the amount of the check.');
  assert.ok(p.$('f-amount').classList.contains('has-error'));
  assert.ok(p.$('f-amount').classList.contains('has-flag'));
  assert.equal(p.$('submit').disabled, true);
  assert.equal(p.$('todo').textContent, 'To submit, correct the field marked in red and confirm the item marked in amber.');

  p.type('amount', '152.00');
  await p.settle();
  assert.equal(p.$('err-amount').textContent, '');
  assert.equal(p.ticks().length, 2);
  assert.equal(p.$('submit').disabled, true);
  for (const tick of p.ticks()) {
    tick.checked = true;
    tick.dispatch('change');
    await p.settle();
  }
  assert.equal(p.$('submit').disabled, false);
  assert.match(p.$('todo').textContent, /^Ready to submit\. Because of the items in amber/);

  // Changing the amount again voids its confirmation.
  p.type('amount', '125.00');
  await p.settle();
  assert.equal(p.$('submit').disabled, true);
  assert.deepEqual(p.ticks().map((x) => x.checked), [true, false]);
  const last = p.ticks()[1];
  last.checked = true;
  last.dispatch('change');
  await p.settle();

  p.$('form').dispatch('submit');
  await until(() => !p.$('done').hidden, 'the result');
  assert.match(p.$('done').textContent, /^Deposit received: our staff will check it/);
  assert.ok(p.$('done').textContent.includes('You typed the amount ($125.00).'));
  assert.equal(p.$('done').className, 'card held');
});

test('page: a photo the server cannot read says so', async (t) => {
  const p = await page(t, answers());
  const input = p.$('camera');
  input.files = [new Blob([Buffer.from('not a photo')], { type: 'image/jpeg' })];
  input.dispatch('change');
  await until(() => p.$('status').className === 'bad', 'the error');
  assert.equal(p.$('status').textContent, 'We could not read this photo. Please try another one.');
  assert.equal(p.$('deposit').hidden, true);
});
