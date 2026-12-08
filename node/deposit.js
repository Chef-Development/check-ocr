// The deposit gate (brief 11). One module decides, for both /api/validate and /api/submit:
//
//   startForm(reading)            the form's starting values, and why each empty field is empty;
//   decide(start, reading, body)  the errors, the flags and the edits for a set of submitted values,
//                                 and how a submission of them ends: refused, held or accepted.
//
// Nothing here trusts the client. decide is given the reading and the starting form the server stored
// itself; from the client it takes only the seven editable values and the list of confirmed flags.
import { accountProblem, routingProblem, isoDate, numericCents, writtenCents } from './rules.js';

export const EDITABLE = ['routing_number', 'account_number', 'check_number', 'amount', 'date', 'payee', 'memo'];
export const SHOWN = ['payer_name', 'payer_address', 'bank_name'];

const NAMES = {
  routing_number: 'routing number', account_number: 'account number', check_number: 'check number',
  amount: 'amount', date: 'date', payee: 'name the check is paid to', memo: 'memo',
};

const present = (v) => typeof v === 'string' && v.trim() !== '';
const quoted = (v) => `“${v.trim()}”`;
export const dollars = (cents) => `$${(cents / 100).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
const plainCents = (cents) => (cents / 100).toFixed(2);
const digitsOnly = (v) => v.replace(/[ -]/g, '');

// ------------------------------------------------------------------ the customer's own values

// An amount in dollars and cents as a customer types it: whole dollars, or dollars and two cents
// digits, with an optional $ and commas between thousands. Null when it is not one. At most twelve
// digits of dollars, so the cents stay exact.
export function amountCents(value) {
  if (typeof value !== 'string') return null;
  const m = value.trim().match(/^\$?\s*(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d{2}))?$/);
  if (!m) return null;
  const whole = m[1].replaceAll(',', '');
  if (whole.replace(/^0+/, '').length > 12) return null;
  return Number(whole) * 100 + Number(m[2] ?? 0);
}

// The canonical form of each field, for telling an edit from a retyping of the same value.
function canonical(field, value, today) {
  if (value === '') return '';
  if (field === 'account_number' && /^\d+(?:[ -]+\d+)*$/.test(value)) return digitsOnly(value);
  if (field === 'amount') return amountCents(value) ?? value;
  if (field === 'date') return isoDate(value, today) ?? value;
  return value;
}

// ------------------------------------------------------------------ the form's starting values

// Each reject reason of brief 10, for a number the reading had twice but cannot be real.
const CANNOT_BE = {
  'routing number not nine digits': 'a routing number has exactly nine digits',
  'routing number all zeros': 'a routing number cannot be all zeros',
  'routing number prefix not assigned': 'no bank uses a routing number that starts with those two digits',
  'routing number check digit': 'its digits do not add up the way a real routing number’s do',
  'account number not digits': 'an account number has only digits',
  'account number too short': 'an account number has at least 5 digits',
  'account number too long': 'an account number has at most 17 digits',
  'account number length not used by this bank': 'this bank’s account numbers have a different number of digits',
};

// Routing and account: filled only when both readings agree and the number passes the reject rule.
function bankStart(field, reading, accountLengths) {
  const label = NAMES[field];
  if (!reading.micr_line_found) {
    return { code: 'no_number_line', text: `We could not find the line of numbers at the bottom of this check. Type the ${label} from your check.` };
  }
  const { whole, crop, agree } = reading.bank[field];
  if (agree) {
    const problem = field === 'routing_number'
      ? routingProblem(whole)
      : accountProblem(whole, reading.bank.routing_number.agree ? reading.bank.routing_number.whole : reading.fields.routing_number, accountLengths);
    if (!problem) return { value: whole };
    return {
      code: 'cannot_be_real',
      text: `We read the ${label} as ${whole}, but that cannot be right: ${CANNOT_BE[problem]}. Type the ${label} from your check.`,
      read: [whole],
    };
  }
  const readings = [whole, crop].filter(present);
  if (readings.length === 2) {
    return { code: 'two_readings', text: `We read this number two ways, ${whole} and ${crop}. Type the one on your check.`, read: readings };
  }
  if (readings.length === 1) {
    return {
      code: 'one_reading',
      text: `We read the ${label} only once, as ${readings[0]}, so we could not check it. Type the ${label} from your check.`,
      read: readings,
    };
  }
  return { code: 'not_read', text: `We could not read the ${label}. Type the ${label} from your check.` };
}

// Amount: filled only when the figures and the words both parse and agree.
function amountStart(reading) {
  const { amount_numeric: figures, amount_written: words } = reading.fields;
  const fc = numericCents(figures);
  const wc = writtenCents(words);
  const read = { figures, words };
  if (fc != null && wc != null && fc === wc) return { value: plainCents(fc) };
  if (fc != null && wc != null) {
    return {
      code: 'amounts_differ',
      text: `The amount in numbers (${dollars(fc)}) and in words (${words.trim()}) do not match. Enter the check’s amount.`,
      read,
    };
  }
  const side = (name, value, cents) => (cents != null ? null : present(value)
    ? `we could not make sense of the amount in ${name}, which we read as ${quoted(value)}`
    : `we could not read the amount in ${name}`);
  if (fc != null || wc != null) {
    const [have, missing] = fc != null
      ? [`We read the amount in numbers as ${dollars(fc)}`, side('words', words, wc)]
      : [`We read the amount in words as ${quoted(words)}`, side('numbers', figures, fc)];
    return { code: 'one_amount', text: `${have}, but ${missing}. Enter the check’s amount.`, read };
  }
  const parts = [side('numbers', figures, fc), side('words', words, wc)].filter((p) => p.includes('which we read'));
  return {
    code: 'no_amount',
    text: parts.length ? `We could not read the amount: ${parts.join(', and ')}. Enter the check’s amount.` : 'We could not read the amount. Enter the check’s amount.',
    read,
  };
}

// The other fields: filled with what was read.
function otherStart(field, reading, today) {
  const v = reading.fields[field];
  if (field === 'date') {
    if (!present(v)) return { code: 'not_read', text: 'We could not read the date. Enter the date written on the check.' };
    const iso = isoDate(v, today);
    if (iso) return { value: iso };
    return { code: 'not_a_date', text: `We read the date as ${quoted(v)}, which is not a real date. Enter the date written on the check.`, read: [v.trim()] };
  }
  if (present(v)) return { value: v.trim() };
  const text = {
    check_number: 'We could not read the check number. Type it if your check has one.',
    payee: 'We could not read who the check is paid to. Type the name on the “Pay to the order of” line.',
    memo: 'We could not read a memo. Type it if your check has one.',
  }[field];
  return { code: 'not_read', text };
}

// The form's starting values: {values, empty, read}. values holds a string for each editable field
// ('' when empty); empty[field] says why a field is empty, in plain words, with what was read; read
// holds what the reading had for the fields the form shows read only.
export function startForm(reading, { accountLengths = {}, today = new Date() } = {}) {
  const values = {};
  const empty = {};
  for (const field of EDITABLE) {
    const start = !reading.whole_reading_valid
      ? { code: 'unreadable', text: `We could not read this check. Type the ${NAMES[field]} from your check.` }
      : field === 'routing_number' || field === 'account_number' ? bankStart(field, reading, accountLengths)
        : field === 'amount' ? amountStart(reading)
          : otherStart(field, reading, today);
    if ('value' in start) values[field] = start.value;
    else {
      values[field] = '';
      empty[field] = start;
    }
  }
  if (!reading.whole_reading_valid) {
    for (const field of ['check_number', 'memo']) empty[field].text = `We could not read this check. Type the ${NAMES[field]} if your check has one.`;
  }
  const shown = Object.fromEntries(SHOWN.map((k) => [k, present(reading.fields[k]) ? reading.fields[k].trim() : null]));
  return { values, empty, shown };
}

// ------------------------------------------------------------------ errors

const ROUTING_ERRORS = {
  'routing number missing': 'Enter the routing number: the nine digits at the bottom left of the check.',
  'routing number not nine digits': 'A routing number has exactly nine digits, with no spaces.',
  'routing number all zeros': 'This is not a real routing number. Check it against your check.',
  'routing number prefix not assigned': 'This is not a real routing number: no bank’s starts with those two digits. Check it against your check.',
  'routing number check digit': 'This is not a real routing number. Check each digit against your check.',
};
const ACCOUNT_ERRORS = {
  'account number missing': 'Enter the account number from the bottom of the check.',
  'account number not digits': 'An account number has only digits.',
  'account number too short': 'An account number has at least 5 digits.',
  'account number too long': 'An account number has at most 17 digits.',
};
const code = (problem) => problem.replaceAll(' ', '_');
const listOr = (ns) => (ns.length === 1 ? `${ns[0]}` : `${ns.slice(0, -1).join(', ')} or ${ns.at(-1)}`);

function formatErrors(values, accountLengths, today) {
  const errors = [];
  const add = (field, c, text) => errors.push({ field, code: c, text });

  const routing = routingProblem(values.routing_number);
  if (routing) add('routing_number', code(routing), ROUTING_ERRORS[routing]);

  const account = accountProblem(values.account_number, values.routing_number, accountLengths);
  if (account === 'account number length not used by this bank') {
    add('account_number', code(account), `This bank’s account numbers have ${listOr(accountLengths[values.routing_number])} digits.`);
  } else if (account) add('account_number', code(account), ACCOUNT_ERRORS[account]);

  if (values.check_number !== '' && !/^\d+$/.test(values.check_number)) {
    add('check_number', 'check_number_not_digits', 'A check number has only digits. Leave it empty if your check has none.');
  }

  if (values.amount === '') add('amount', 'amount_missing', 'Enter the amount of the check.');
  else if (amountCents(values.amount) == null) add('amount', 'amount_not_an_amount', 'Enter the amount in dollars and cents, like 125.00.');
  else if (amountCents(values.amount) === 0) add('amount', 'amount_zero', 'The amount cannot be zero.');

  if (values.date === '') add('date', 'date_missing', 'Enter the date written on the check.');
  else if (isoDate(values.date, today) == null) add('date', 'date_not_real', 'This is not a real date. Enter the date written on the check.');

  if (values.payee === '') add('payee', 'payee_missing', 'Enter the name the check is paid to.');
  return errors;
}

// ------------------------------------------------------------------ flags

const FIELD_WORDS = { routing_number: 'routing number', account_number: 'account number', amount: 'amount' };
const shownValue = (field, v) => (field === 'amount' && amountCents(v) != null ? dollars(amountCents(v)) : v);

function readingFlags(reading, start) {
  const flags = [];
  const add = (c, field, text) => flags.push({ code: c, field, text });
  if (!reading.whole_reading_valid) {
    add('unusable_reading', null, 'We could not read this check, so everything on this form comes from you.');
    return flags;   // every other flag of the reading would only say the same thing again
  }
  const amount = start.empty.amount;
  if (amount?.code === 'amounts_differ') {
    add('amounts_disagree', 'amount', `The amount in numbers (${dollars(numericCents(amount.read.figures))}) and the amount in words (${amount.read.words.trim()}) on this check were read as different amounts.`);
  } else if (amount?.code === 'one_amount') {
    add('amount_read_once', 'amount', `We could read only one of the two amounts on this check, the one in ${numericCents(amount.read.figures) != null ? 'numbers' : 'words'}.`);
  } else if (amount) add('amount_not_read', 'amount', 'We could not read the amount on this check.');
  if (reading.fields.signature_present !== true) add('no_signature', null, 'We did not find a signature on this check.');
  if (!reading.micr_line_found) add('no_number_line', null, 'We could not find the line of numbers at the bottom of this check.');
  else {
    for (const field of ['routing_number', 'account_number']) {
      if (!reading.bank[field].agree) add(`${field}_readings_differ`, field, `We read the ${FIELD_WORDS[field]} on this check two different ways.`);
    }
  }
  return flags;
}

function editFlags(values, start, today) {
  const flags = [];
  for (const field of ['routing_number', 'account_number', 'amount']) {
    const old = start.values[field];
    const now = values[field];
    if (now === '' || canonical(field, now, today) === canonical(field, old, today)) continue;
    flags.push({
      code: `${field}_changed`,
      field,
      text: old === ''
        ? `You typed the ${FIELD_WORDS[field]} (${shownValue(field, now)}). We could not read one we were sure of.`
        : `You changed the ${FIELD_WORDS[field]} from ${shownValue(field, old)} to ${shownValue(field, now)}.`,
    });
  }
  return flags;
}

// ------------------------------------------------------------------ the decision

// The submitted values as the gate reads them: each editable field as a trimmed string ('' for
// anything that is not a string). Everything else the client sends is dropped.
export function cleanValues(raw) {
  const src = raw !== null && typeof raw === 'object' && !Array.isArray(raw) ? raw : {};
  return Object.fromEntries(EDITABLE.map((k) => [k, typeof src[k] === 'string' ? src[k].trim() : '']));
}

function cleanConfirmations(raw) {
  return new Set(Array.isArray(raw) ? raw.filter((c) => typeof c === 'string') : []);
}

// decide(start, reading, {values, confirmations}) -> {status, values, normalized, errors, flags, edits}.
//   start, reading: what the server stored for the reading id;
//   values: the seven editable values as submitted; confirmations: the codes of the flags confirmed.
// status is 'refused' when there is any error (a flag not confirmed is one), else 'held' when there
// is any flag, else 'accepted'. A confirmation of a flag that is not raised is ignored.
export function decide(start, reading, body, { accountLengths = {}, today = new Date() } = {}) {
  const src = body !== null && typeof body === 'object' ? body : {};
  const values = cleanValues(src.values);
  const confirmed = cleanConfirmations(src.confirmations);

  const errors = formatErrors(values, accountLengths, today);
  const flags = [...readingFlags(reading, start), ...editFlags(values, start, today)]
    .map((f) => ({ ...f, confirmed: confirmed.has(f.code) }));
  for (const f of flags) {
    if (!f.confirmed) errors.push({ field: f.field, code: 'flag_not_confirmed', flag: f.code, text: 'Please confirm this before you submit.' });
  }

  const edits = EDITABLE
    .filter((field) => canonical(field, values[field], today) !== canonical(field, start.values[field], today))
    .map((field) => ({ field, old: start.values[field], new: values[field] }));

  const normalized = {
    routing_number: values.routing_number || null,
    account_number: values.account_number && /^\d+(?:[ -]+\d+)*$/.test(values.account_number) ? digitsOnly(values.account_number) : values.account_number || null,
    check_number: values.check_number || null,
    amount_cents: amountCents(values.amount),
    date: isoDate(values.date, today),
    payee: values.payee || null,
    memo: values.memo || null,
  };
  const status = errors.length ? 'refused' : flags.length ? 'held' : 'accepted';
  return { status, values, normalized, errors, flags, edits };
}
