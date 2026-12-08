import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  routingValid, numericCents, writtenCents, isoDate, accept, bankReadings, bankSource, REASONS, rejectReasons, outcome,
} from '../rules.js';

const TODAY = new Date('2026-12-06T12:00:00Z');
const each = (cases, fn) => { for (const [input, expected] of Object.entries(cases)) assert.equal(fn(input), expected, input); };

test('routing numbers', () => {
  each({
    '011000015': true,
    '011000016': false,
    '01100001': false,
    '000000000': false,
    '990000000': false,
    '500000007': false,
  }, routingValid);
  for (let i = 0; i < 9; i++) {
    const wrong = [...'011000015'];
    wrong[i] = String((Number(wrong[i]) + 1) % 10);
    assert.equal(routingValid(wrong.join('')), false, `single-digit error at position ${i}`);
  }
});

test('amount in figures', () => {
  each({
    '$1,234.56': 123456, '1234': 123400, '125 00/100': 12500, '$ 87 xx/100': 8700,
    '**250.00**': 25000, '60.-': 6000, '0.50': 50, '$.75': 75,
    '45.5': null, '100 00': null, '1 000.00': null, '1,23': null, '1.234,56': null,
    '12.345': null, '12/100': null, 'abc': null, '': null,
  }, numericCents);
});

test('amount in words', () => {
  each({
    'One thousand two hundred thirty-four and 56/100': 123456,
    'Forty five dollars and no/100': 4500,
    'Twelve hundred and xx/100 dollars': 120000,
    'Twenty-one hundred': 210000,
    'One hundred and five': 10500,
    'One thousand one': 100100,
    'Ten thousand five hundred twenty and no/100': 1052000,
    'One hundred thousand and 00/100': 10000000,
    'Seven and fifty cents': 750,
    'Five hundred dollars and 5 cents': 50005,
    'Two hundred fifty only': 25000,
    '1,250 and 00/100': 125000,
    'and 50/100': 50,
    'Fifty and fifty': null,
    'one hundred hundred': null,
    'Fifty-five and 1/2': null,
    'five five': null,
    'one thousand two million': null,
    'one hundred 25': null,
    'Fourty dollars': null,
    'Seven and one hundred cents': null,
  }, writtenCents);
});

test('dates', () => {
  each({
    '12/06/2026': '2026-12-06', '2-29-24': '2024-02-29', 'Dec 6, 2026': '2026-12-06',
    'December 6th 2026': '2026-12-06', '6 Dec 2026': '2026-12-06', '2026-12-06': '2026-12-06',
    '12/06/99': '1999-12-06', '1/5/27': '2027-01-05',
    '12-6-0026': null, 'Junk 13 2026': null, '2/30/2026': null, '02/29/2025': null,
    '12/06/2031': null, '12/6': null, 'soon': null,
  }, (text) => isoDate(text, TODAY));
});


// The decision: training/reading.py's accept (tests/test_reading_07.py holds the Python side).
const good = {
  routing_number: '011000015', account_number: '12345678', check_number: '1001',
  amount_numeric: '12.50', amount_written: 'twelve and 50/100', date: '12/01/2026',
  payee: 'Ann Lee', signature_present: true,
};
const bankOf = (whole, crop = whole) => bankReadings(whole, crop);
const why = (changes = {}, crop, noMicr = false) => {
  const fields = { ...good, ...changes };
  return accept(fields, bankOf(fields, crop === undefined ? fields : crop), noMicr, TODAY);
};

test('a consistent check passes', () => {
  assert.deepEqual(why(), []);
});

test('each rule of the decision', () => {
  assert.deepEqual(why({}, undefined, true), ['no MICR line']);
  assert.deepEqual(why({ routing_number: '011000016' }), ['routing check']);
  assert.deepEqual(why({ routing_number: null }), ['routing check', 'routing_number readings differ']);
  assert.deepEqual(why({}, { ...good, routing_number: '021000021' }), ['routing_number readings differ']);
  assert.deepEqual(why({}, { ...good, account_number: '12345679' }), ['account_number readings differ']);
  assert.deepEqual(why({}, { ...good, check_number: '1002' }), [], 'the check number is not compared');
  assert.deepEqual(why({ amount_numeric: '12.5O' }), ['amount does not parse']);
  assert.deepEqual(why({ amount_written: null }), ['amount does not parse']);
  assert.deepEqual(why({ amount_numeric: '21.50' }), ['amounts disagree']);
  assert.deepEqual(why({ date: '2/30/2026' }), ['date']);
  assert.deepEqual(why({ date: '12/01/2031' }), ['date']);
  assert.deepEqual(why({ payee: '  ' }), ['payee']);
  assert.deepEqual(why({ signature_present: false }), ['signature']);
  assert.deepEqual(why({ signature_present: 'yes', payee: 42 }), ['payee', 'signature']);
  assert.deepEqual(accept(null, bankOf(null, null), false, TODAY), ['routing check', 'routing_number readings differ',
    'account_number readings differ', 'amount does not parse', 'date', 'payee', 'signature']);
  for (const reason of ['no MICR line', 'routing check', 'routing_number readings differ', 'account_number readings differ',
    'amount does not parse', 'amounts disagree', 'date', 'payee', 'signature']) assert.ok(REASONS[reason], reason);
});

test('the two readings agree only on the same non-empty string', () => {
  const b = bankReadings({ routing_number: '011000015', account_number: '', check_number: null },
    { routing_number: '011000015', account_number: '', check_number: null });
  assert.deepEqual(b.routing_number, { whole: '011000015', crop: '011000015', agree: true });
  assert.equal(b.account_number.agree, false);
  assert.equal(b.check_number.agree, false);
  assert.deepEqual(bankReadings(null, null).routing_number, { whole: null, crop: null, agree: false });
});

test('decision 5: which reading of the bank numbers is served', () => {
  const src = (w, c) => bankSource(bankReadings({ routing_number: w }, { routing_number: c }));
  assert.equal(src('011000015', '011000015'), null, 'readings agree');
  assert.equal(src('011000015', '011000016'), 'whole', 'only the whole photo passes');
  assert.equal(src('011000016', '011000015'), 'crop', 'only the crop passes');
  assert.equal(src('011000015', null), 'whole', 'no crop reading, the whole photo passes');
  assert.equal(src('011000015', '021000021'), null, 'both pass');
  assert.equal(src('011000016', '011000017'), null, 'neither passes');
  assert.equal(src(123, '011000016'), null, 'a number is not a routing number');
});

// Decision 9, on the cases tests/test_working_reader.py also runs.
test('reject: the shared cases', () => {
  const cases = JSON.parse(readFileSync(new URL('./fixtures/reject.json', import.meta.url), 'utf8'));
  assert.ok(cases.length > 30);
  for (const c of cases) {
    assert.deepEqual(rejectReasons(c.fields, c.account_lengths), c.reject, c.name);
    for (const r of c.reject) assert.ok(REASONS[r], r);
  }
});

test('reject, review, pass', () => {
  assert.equal(outcome([], []), 'pass');
  assert.equal(outcome([], ['date']), 'review');
  assert.equal(outcome(['routing number check digit'], ['routing check']), 'reject');
  assert.deepEqual(rejectReasons(null), ['routing number missing', 'account number missing']);
});
