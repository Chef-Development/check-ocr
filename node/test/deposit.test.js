import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { startForm, decide, amountCents, EDITABLE } from '../deposit.js';

const FIXTURE = JSON.parse(readFileSync(new URL('./fixtures/deposits.json', import.meta.url), 'utf8'));
const TODAY = new Date(`${FIXTURE.today}T12:00:00Z`);

const isObject = (v) => v !== null && typeof v === 'object' && !Array.isArray(v);
function merged(base, patch) {
  if (!isObject(base) || !isObject(patch)) return structuredClone(patch);
  const out = structuredClone(base);
  for (const [k, v] of Object.entries(patch)) out[k] = k in out ? merged(out[k], v) : structuredClone(v);
  return out;
}

// One case of the fixture: the reading, its starting form, the submission and what the gate decides.
export function runCase(c) {
  const reading = merged(FIXTURE.base, c.reading ?? {});
  const options = { accountLengths: c.account_lengths ?? {}, today: TODAY };
  const start = startForm(reading, options);
  const values = { ...start.values, ...(c.values ?? {}) };
  const confirmations = c.confirm === 'all'
    ? decide(start, reading, { values }, options).flags.map((f) => f.code)
    : c.confirm ?? [];
  return { start, result: decide(start, reading, { values, confirmations }, options) };
}

const errorKey = (e) => (e.code === 'flag_not_confirmed' ? `flag:${e.flag}` : `${e.field}:${e.code}`);

for (const c of FIXTURE.cases) {
  test(`deposit: ${c.name}`, () => {
    const { start, result } = runCase(c);
    const want = c.expect;
    if (want.start?.values) assert.deepEqual(start.values, want.start.values);
    if (want.start?.empty) {
      assert.deepEqual(Object.fromEntries(Object.entries(start.empty).map(([k, v]) => [k, v.code])), want.start.empty);
    }
    for (const [field, text] of Object.entries(want.start?.texts ?? {})) assert.equal(start.empty[field].text, text);
    // An empty field always says why; a filled one never does.
    for (const field of EDITABLE) {
      if (start.values[field] === '') assert.ok(start.empty[field]?.text, `${field} is empty with no reason`);
      else assert.equal(start.empty[field], undefined);
    }
    assert.equal(result.status, want.status);
    assert.deepEqual(result.errors.map(errorKey), want.errors);
    assert.deepEqual(result.flags.map((f) => f.code), want.flags);
    assert.deepEqual(result.edits.map((e) => e.field), want.edits);
    for (const [code, text] of Object.entries(want.flag_texts ?? {})) assert.equal(result.flags.find((f) => f.code === code).text, text);
    for (const [field, text] of Object.entries(want.error_texts ?? {})) assert.equal(result.errors.find((e) => e.field === field).text, text);
    for (const e of result.errors) assert.ok(e.text, `${errorKey(e)} has no words`);
    for (const f of result.flags) assert.ok(f.text, `${f.code} has no words`);
  });
}

test('deposit: the fixture names every reason a field can be empty for, every error and every flag', () => {
  const empty = new Set();
  const errors = new Set();
  const flags = new Set();
  for (const c of FIXTURE.cases) {
    const { start, result } = runCase(c);
    for (const v of Object.values(start.empty)) empty.add(v.code);
    for (const e of result.errors) errors.add(e.code);
    for (const f of result.flags) flags.add(f.code);
  }
  assert.deepEqual([...empty].sort(), ['amounts_differ', 'cannot_be_real', 'no_amount', 'no_number_line', 'not_a_date', 'not_read',
    'one_amount', 'one_reading', 'two_readings', 'unreadable']);
  assert.deepEqual([...errors].sort(), ['account_number_length_not_used_by_this_bank', 'account_number_missing', 'account_number_not_digits',
    'account_number_too_long', 'account_number_too_short', 'amount_missing', 'amount_not_an_amount', 'amount_zero',
    'check_number_not_digits', 'date_missing', 'date_not_real', 'flag_not_confirmed', 'payee_missing', 'routing_number_all_zeros',
    'routing_number_check_digit', 'routing_number_missing', 'routing_number_not_nine_digits', 'routing_number_prefix_not_assigned']);
  assert.deepEqual([...flags].sort(), ['account_number_changed', 'account_number_readings_differ', 'amount_changed', 'amount_not_read',
    'amount_read_once', 'amounts_disagree', 'no_number_line', 'no_signature', 'routing_number_changed', 'routing_number_readings_differ',
    'unusable_reading']);
});

test('deposit: the gate takes only the seven values and the confirmations from the client', () => {
  const reading = FIXTURE.base;
  const start = startForm(reading, { today: TODAY });
  const result = decide(start, reading, {
    values: { ...start.values, payer_name: 'Mallory', signature_present: true, extra: 'x' },
    confirmations: 'all',
    reading: { ...reading, whole_reading_valid: false },
    status: 'accepted',
  }, { today: TODAY });
  assert.deepEqual(Object.keys(result.values), EDITABLE);
  assert.equal(result.status, 'accepted');
  assert.deepEqual(decide(start, reading, null, { today: TODAY }).status, 'refused');
  assert.deepEqual(decide(start, reading, { values: 'nonsense', confirmations: {} }, { today: TODAY }).errors.length, 5);
});

test('deposit: amounts as customers type them', () => {
  const cases = {
    '125.00': 12500, '125': 12500, '$125.00': 12500, '$ 125.00': 12500, '1,250.00': 125000, '0.07': 7, ' 9.99 ': 999,
    '12.5': null, '12.505': null, '1,25.00': null, '-1.00': null, '1e3': null, '': null, 'twelve': null, '125.00 USD': null,
    '9999999999999.00': null, '999999999999.99': 99999999999999,
  };
  for (const [text, cents] of Object.entries(cases)) assert.equal(amountCents(text), cents, text);
});
