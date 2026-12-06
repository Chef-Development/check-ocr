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

export function review(fields, today = new Date()) {
  const routing = text(fields.routing_number);
  const account = text(fields.account_number);
  const accountDigits = account && /^[\d -]+$/.test(account) ? account.replace(/\D/g, '') : '';
  const figures = numericCents(fields.amount_numeric);
  const words = writtenCents(fields.amount_written);
  const amount = words ?? figures;
  const date = isoDate(fields.date, today);

  const problems = {
    routing_number: !routing ? 'not found' : routingValid(routing) ? null : 'not a valid routing number',
    account_number:
      !account ? 'not found'
      : accountDigits.length >= 4 && accountDigits.length <= 17 ? null
      : 'not a clean run of digits',
    amount:
      figures == null && words == null ? 'not found'
      : figures == null || words == null ? 'only one of the two amounts could be read'
      : figures !== words ? 'figures and words disagree'
      : amount === 0 ? 'amount is zero'
      : null,
    date: date ? null : 'missing or not a valid date',
    payee: text(fields.payee) ? null : 'not found',
    signature_present: fields.signature_present === true ? null : 'no signature found',
  };
  const issues = Object.entries(problems)
    .filter(([, reason]) => reason)
    .map(([field, reason]) => ({ field, reason }));

  return { decision: issues.length ? 'review' : 'pass', issues, amount_cents: amount, date };
}
