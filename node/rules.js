const numbered = (words, first, step = 1) => new Map(words.split(' ').map((w, i) => [w, first + i * step]));
const ONES = numbered('one two three four five six seven eight nine', 1);
const TEENS = numbered('ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen', 10);
const TENS = numbered('twenty thirty forty fifty sixty seventy eighty ninety', 20, 10);
const SCALES = new Map([['thousand', 1e3], ['million', 1e6]]);
const FILLER = new Set(['dollars', 'dollar', 'only', 'exactly', 'even']);
const MONTHS = new Map(
  'january february march april may june july august september october november december'
    .split(' ')
    .flatMap((name, i) => [[name, i + 1], [name.slice(0, 3), i + 1]])
    .concat([['sept', 9]]),
);

const WHOLE = String.raw`(\d{1,3}(?:,\d{3})+|\d+)`;
const DECIMAL = new RegExp(`^${WHOLE}?(?:\\.(\\d{2}))?$`);
const OVER_100 = new RegExp(`^${WHOLE}\\s+(\\d{1,2}|xx|no)\\s*/\\s*100$`, 'i');
const FRACTION = /(\d{1,2}|xx|no|zero)\s*\/\s*100/;
const SPELLED_CENTS = /^(.*)\band\s+(\d{1,2}|[a-z][a-z -]*?)\s+cents?\b(.*)$/s;

const tokenize = (s) => s.split(/[^a-z0-9]+/).filter(Boolean);
const text = (v) => (typeof v === 'string' && v.trim() ? v.trim() : null);

export function routingValid(routing) {
  if (!/^\d{9}$/.test(routing) || routing === '000000000') return false;
  const prefix = Number(routing.slice(0, 2));
  const assigned = prefix <= 12 || (prefix >= 21 && prefix <= 32) || (prefix >= 61 && prefix <= 72) || prefix === 80;
  const d = [...routing].map(Number);
  return assigned && (3 * (d[0] + d[3] + d[6]) + 7 * (d[1] + d[4] + d[7]) + d[2] + d[5] + d[8]) % 10 === 0;
}

export function numericCents(value) {
  if (typeof value !== 'string') return null;
  const t = value.trim().replace(/^[$*\s]+|[*\s]+$/g, '').replace(/\.?[-–—]+$/, '');
  const whole = (s) => Number(s.replaceAll(',', ''));
  const over = t.match(OVER_100);
  if (over) return whole(over[1]) * 100 + (Number(over[2]) || 0);
  const m = t.match(DECIMAL);
  if (!m || (m[1] == null && m[2] == null)) return null;
  return whole(m[1] ?? '0') * 100 + Number(m[2] ?? 0);
}

// Accepts only well-formed number phrases, so a misread never turns into a plausible amount.
function wordsToNumber(tokens) {
  if (tokens.length === 1 && tokens[0] === 'zero') return 0;
  let total = 0;
  let group = 0;
  let hundred = false;
  let ceiling = Infinity;
  let last = 'start';
  for (const w of tokens) {
    const open = last === 'start' || last === 'hundred' || last === 'scale' || last === 'and';
    if (w === 'and') {
      if (last !== 'hundred' && last !== 'scale') return null;
      last = 'and';
    } else if (ONES.has(w)) {
      if (!open && last !== 'tens') return null;
      group += ONES.get(w);
      last = 'ones';
    } else if (TEENS.has(w) || TENS.has(w)) {
      if (!open) return null;
      group += TEENS.get(w) ?? TENS.get(w);
      last = TENS.has(w) ? 'tens' : 'teen';
    } else if (w === 'hundred') {
      if (hundred || last === 'and' || group < 1 || group > 99) return null;
      group *= 100;
      hundred = true;
      last = 'hundred';
    } else if (SCALES.has(w)) {
      const scale = SCALES.get(w);
      if (last === 'and' || group < 1 || scale >= ceiling) return null;
      total += group * scale;
      group = 0;
      hundred = false;
      ceiling = scale;
      last = 'scale';
    } else return null;
  }
  return last === 'start' || last === 'and' ? null : total + group;
}

export function writtenCents(value) {
  if (typeof value !== 'string') return null;
  const t = value.toLowerCase().replace(/(\d),(?=\d{3}\b)/g, '$1');
  let head = t;
  let tail = '';
  let cents = null;
  const fraction = t.match(FRACTION);
  const spelled = fraction ? null : t.match(SPELLED_CENTS);
  if (fraction) {
    head = t.slice(0, fraction.index);
    tail = t.slice(fraction.index + fraction[0].length);
    cents = Number(fraction[1]) || 0;
  } else if (spelled) {
    [, head, , tail] = spelled;
    cents = /^\d/.test(spelled[2]) ? Number(spelled[2]) : wordsToNumber(tokenize(spelled[2]));
    if (cents == null || cents > 99) return null;
  }
  if (head.includes('/') || !tokenize(tail).every((w) => FILLER.has(w))) return null;

  const tokens = tokenize(head);
  while (tokens.length && (FILLER.has(tokens.at(-1)) || tokens.at(-1) === 'and')) tokens.pop();
  let dollars;
  if (!tokens.length) dollars = cents == null ? null : 0;
  else if (tokens.length === 1 && /^\d+$/.test(tokens[0])) dollars = Number(tokens[0]);
  else dollars = wordsToNumber(tokens);
  return dollars == null ? null : dollars * 100 + (cents ?? 0);
}

export function isoDate(value, today = new Date()) {
  if (typeof value !== 'string') return null;
  const t = value.trim().toLowerCase();
  let y, m, d, x;
  if ((x = t.match(/^(\d{4})-(\d{1,2})-(\d{1,2})$/))) [y, m, d] = [x[1], x[2], x[3]];
  else if ((x = t.match(/^(\d{1,2})[/.-](\d{1,2})[/.-](\d{2}|\d{4})$/))) [m, d, y] = [x[1], x[2], x[3]];
  else if ((x = t.match(/^([a-z]+)\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{2}|\d{4})$/))) [m, d, y] = [MONTHS.get(x[1]), x[2], x[3]];
  else if ((x = t.match(/^(\d{1,2})(?:st|nd|rd|th)?\s+([a-z]+)\.?,?\s+(\d{2}|\d{4})$/))) [d, m, y] = [x[1], MONTHS.get(x[2]), x[3]];
  else return null;

  const latest = today.getUTCFullYear() + 1;
  let year = Number(y);
  if (y.length === 2) year += 2000 + year > latest ? 1900 : 2000;
  [m, d] = [Number(m), Number(d)];
  if (!m || year < 1900 || year > latest) return null;
  const date = new Date(Date.UTC(year, m - 1, d));
  const real = date.getUTCFullYear() === year && date.getUTCMonth() === m - 1 && date.getUTCDate() === d;
  return real ? date.toISOString().slice(0, 10) : null;
}

// ------------------------------------------------------------------ the two readings and the decision

export const BANK_FIELDS = ['routing_number', 'account_number', 'check_number'];
const value = (reading, name) => (reading && reading[name] !== undefined ? reading[name] : null);

// The bank numbers read twice, from the whole photo and from the MICR crop (training/reading.py's
// bank_readings): agree only when both give the same non-empty string. whole and crop are the
// parsed replies, or null when a reply is missing or not a JSON object.
export function bankReadings(whole, crop) {
  return Object.fromEntries(BANK_FIELDS.map((name) => {
    const w = value(whole, name);
    const c = value(crop, name);
    return [name, { whole: w, crop: c, agree: typeof w === 'string' && w !== '' && w === c }];
  }));
}

// Decision 5 (brief 10): when the two routing readings differ and exactly one passes its check
// digit, that reading's routing, account and check numbers are served. 'whole' or 'crop', else null
// (the reading's own fields are served: the crop's, where it read them).
export function bankSource(bank) {
  if (bank.routing_number.agree) return null;
  const whole = typeof bank.routing_number.whole === 'string' && routingValid(bank.routing_number.whole);
  const crop = typeof bank.routing_number.crop === 'string' && routingValid(bank.routing_number.crop);
  if (whole === crop) return null;
  return whole ? 'whole' : 'crop';
}

const present = (v) => typeof v === 'string' && v.trim() !== '';

// training/reading.py's accept, unchanged, with "no MICR line" for Python's "plain paper": the
// reasons a check does not pass, in Python's order and words. An empty list is a pass.
export function accept(fields, bank, noMicrLine, today = new Date()) {
  const get = (k) => (fields == null ? null : value(fields, k));
  const why = [];
  if (noMicrLine) why.push('no MICR line');
  if (!(typeof get('routing_number') === 'string' && routingValid(get('routing_number')))) why.push('routing check');
  for (const name of ['routing_number', 'account_number']) {
    if (!bank[name].agree) why.push(`${name} readings differ`);
  }
  const fig = numericCents(get('amount_numeric'));
  const words = writtenCents(get('amount_written'));
  if (fig == null || words == null) why.push('amount does not parse');
  else if (fig !== words) why.push('amounts disagree');
  if (isoDate(get('date'), today) == null) why.push('date');
  if (!present(get('payee'))) why.push('payee');
  if (get('signature_present') !== true) why.push('signature');
  return why;
}

// Each reason in plain words, for the page.
export const REASONS = {
  'no MICR line': 'No line of bank numbers was found along the bottom edge. A check without one never passes on its own.',
  'routing check': 'The routing number is missing or fails its check digit.',
  'routing_number readings differ': 'The two readings of the routing number (whole photo and close-up) differ.',
  'account_number readings differ': 'The two readings of the account number (whole photo and close-up) differ.',
  'amount does not parse': 'One of the two amounts could not be read as an amount.',
  'amounts disagree': 'The amount in figures and the amount in words disagree.',
  date: 'The date is missing or is not a real date.',
  payee: 'No payee was read.',
  signature: 'No signature was found.',
};

// ------------------------------------------------------------------ decision 9: reject

// Brief 10, decision 9 (the owner's rule): a check is rejected outright, with no person, when its
// routing or account number as served cannot be a real one. training/rules.py holds the same rule,
// and both are tested on test/fixtures/reject.json.
const assignedPrefix = (p) => p <= 12 || (p >= 21 && p <= 32) || (p >= 61 && p <= 72) || p === 80;

// Why a routing number cannot be real, or null when it can be.
export function routingProblem(routing) {
  if (typeof routing !== 'string' || routing.trim() === '') return 'routing number missing';
  if (!/^\d{9}$/.test(routing)) return 'routing number not nine digits';
  if (routing === '000000000') return 'routing number all zeros';
  if (!assignedPrefix(Number(routing.slice(0, 2)))) return 'routing number prefix not assigned';
  if (!routingValid(routing)) return 'routing number check digit';
  return null;
}

// Why an account number cannot be real, or null. Spaces and dashes between digits are dropped
// first; US account numbers run from 5 to 17 digits. accountLengths maps a routing number to the
// account lengths that bank uses; a listed bank rejects any other length.
export function accountProblem(account, routing, accountLengths = {}) {
  if (typeof account !== 'string' || account.trim() === '') return 'account number missing';
  const t = account.trim();
  if (!/^\d+(?:[ -]+\d+)*$/.test(t)) return 'account number not digits';
  const n = t.replace(/[ -]/g, '').length;
  if (n < 5) return 'account number too short';
  if (n > 17) return 'account number too long';
  const lengths = typeof routing === 'string' && Object.hasOwn(accountLengths, routing) ? accountLengths[routing] : null;
  if (lengths && !lengths.includes(n)) return 'account number length not used by this bank';
  return null;
}

export function rejectReasons(fields, accountLengths = {}) {
  const get = (k) => (fields == null ? null : value(fields, k));
  return [routingProblem(get('routing_number')), accountProblem(get('account_number'), get('routing_number'), accountLengths)]
    .filter(Boolean);
}

// pass, review or reject, from the reject reasons and accept's reasons.
export const outcome = (reject, review) => (reject.length ? 'reject' : review.length ? 'review' : 'pass');

Object.assign(REASONS, {
  'routing number missing': 'No routing number was read.',
  'routing number not nine digits': 'The routing number is not exactly nine digits.',
  'routing number all zeros': 'The routing number is all zeros.',
  'routing number prefix not assigned': 'The routing number starts with two digits no Federal Reserve district uses.',
  'routing number check digit': 'The routing number fails its check digit, so it cannot be a real one.',
  'account number missing': 'No account number was read.',
  'account number not digits': 'The account number holds something other than digits.',
  'account number too short': 'The account number has fewer than 5 digits.',
  'account number too long': 'The account number has more than 17 digits.',
  'account number length not used by this bank': 'This bank does not use account numbers of this length.',
});
