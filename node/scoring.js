// training/scoring.py's definitions, for node/evaluate.js: a reading against a check's label.
import { numericCents, writtenCents, isoDate } from './rules.js';

const MISSING = Symbol('missing'); // a field the output does not give, or every field of an invalid output
const DIGIT_FIELDS = ['routing_number', 'account_number', 'check_number'];
const TEXT_FIELDS = ['payee', 'payer_name', 'payer_address', 'bank_name', 'memo'];

const get = (out, key) => (out == null || !(key in out) ? MISSING : out[key]);
const fold = (s) => s.split(/\s+/).filter(Boolean).join(' ').toLowerCase();
const nullRule = (expected, v) => (expected !== null ? null : v === null);

function exact(expected, v) {
  const rule = nullRule(expected, v);
  return rule ?? (typeof v === 'string' && v === expected);
}

function folded(expected, v) {
  const rule = nullRule(expected, v);
  return rule ?? (typeof v === 'string' && fold(v) === fold(expected));
}

function sameCents(expected, v, parser) {
  const rule = nullRule(expected, v);
  if (rule !== null) return rule;
  const want = parser(expected);
  if (want == null) return typeof v === 'string' && v === expected;
  return typeof v === 'string' && parser(v) === want;
}

function predictedCents(figures, words) {
  if (words !== null && words !== MISSING) return typeof words === 'string' ? writtenCents(words) : null;
  return typeof figures === 'string' ? numericCents(figures) : null;
}

function amountCorrect(label, figures, words) {
  if (label.amount_cents === null) return figures === null && words === null;
  const cents = predictedCents(figures, words);
  return cents != null && cents === label.amount_cents;
}

function dateCorrect(label, v, today) {
  const rule = nullRule(label.date, v);
  return rule ?? (typeof v === 'string' && isoDate(v, today) === label.date_iso);
}

// Every measure for one check; out is the reading's fields, or null when the whole-photo reply was
// not a JSON object (every field of it is then wrong, as in Python).
export function scoreFull(label, out, today = new Date()) {
  const r = Object.fromEntries(DIGIT_FIELDS.map((k) => [k, exact(label[k], get(out, k))]));
  const fig = get(out, 'amount_numeric');
  const words = get(out, 'amount_written');
  r.amount = amountCorrect(label, fig, words);
  r.amount_numeric = sameCents(label.amount_numeric, fig, numericCents);
  r.amount_numeric_strict = exact(label.amount_numeric, fig);
  r.amount_written = sameCents(label.amount_written, words, writtenCents);
  r.amount_written_strict = exact(label.amount_written, words);
  r.date = dateCorrect(label, get(out, 'date'), today);
  r.date_strict = exact(label.date, get(out, 'date'));
  for (const k of TEXT_FIELDS) {
    r[k] = folded(label[k], get(out, k));
    r[`${k}_strict`] = exact(label[k], get(out, k));
  }
  const sig = get(out, 'signature_present');
  r.signature_present = typeof sig === 'boolean' && sig === label.signature_present;
  r.primary = r.routing_number && r.account_number && r.amount;
  r.invalid = out == null;
  return r;
}

export const isPlainPaper = (label) => label.style.family === 'plain_paper';
export const checkId = (label) =>
  `${label.unit.set}-${String(label.unit.position).padStart(4, '0')}-${String(label.unit.check).padStart(2, '0')}`;
