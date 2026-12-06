import test from 'node:test';
import assert from 'node:assert/strict';
import { routingValid, numericCents, writtenCents, isoDate, review } from '../rules.js';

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

const good = {
  routing_number: '011000015', account_number: '000123456789', check_number: '1042',
  amount_numeric: '$125.00', amount_written: 'One hundred twenty-five and 00/100',
  date: '12/06/2026', payee: 'Acme Hardware', signature_present: true,
};
const flagged = (changes) => review({ ...good, ...changes }, TODAY).issues.map((i) => i.field);

test('a consistent check passes', () => {
  assert.deepEqual(review(good, TODAY), { decision: 'pass', issues: [], amount_cents: 12500, date: '2026-12-06' });
});

test('mismatched amounts go to review and the words govern', () => {
  const result = review({ ...good, amount_numeric: '$152.00' }, TODAY);
  assert.deepEqual(result.issues, [{ field: 'amount', reason: 'figures and words disagree' }]);
  assert.equal(result.amount_cents, 12500);
});

test('misread bank numbers are never cleaned into a pass', () => {
  assert.deepEqual(flagged({ account_number: '123456789⑈1042' }), ['account_number']);
  assert.deepEqual(flagged({ account_number: 'l23456789O' }), ['account_number']);
  assert.deepEqual(flagged({ routing_number: '0110 00015' }), ['routing_number']);
  assert.deepEqual(flagged({ account_number: '0001 2345-6789' }), []);
});

test('each remaining rule flags its own field', () => {
  assert.deepEqual(flagged({ routing_number: null, account_number: null }), ['routing_number', 'account_number']);
  assert.deepEqual(flagged({ amount_numeric: '$0.00', amount_written: 'Zero and 00/100' }), ['amount']);
  assert.deepEqual(flagged({ amount_written: null }), ['amount']);
  assert.deepEqual(flagged({ date: null, payee: '  ', signature_present: false }), ['date', 'payee', 'signature_present']);
  assert.deepEqual(flagged({ payee: 42, signature_present: 'yes' }), ['payee', 'signature_present']);
});
