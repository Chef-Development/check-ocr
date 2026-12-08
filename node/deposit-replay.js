// Brief 11, QA 3 and 4: recorded readings through the deposit gate, without the GPU.
//
//   node node/deposit-replay.js [--today 2026-12-08] [--out runs/11/replay]
//
// Each check's recorded replies go through pipeline.js's conclude (the merge and rules readCheck
// uses), then deposit.js's startForm and decide, as the server runs them. Customers are played
// against the form:
//
//   probes (report 08's mode D replies, runs/08/generate/new-adapter/probes.jsonl; every probe's two
//   amounts differ):
//     as-filled    submits the form as filled, types the check's figures where the amount is empty,
//                  and confirms every flag;
//     fixer        the same, and also types the label's value into every other field that is wrong
//                  or empty, to show what holds a probe once nothing else stops it;
//   development (brief 10's Node.js run, runs/10/node/development.jsonl):
//     as-filled    submits the form as filled and confirms every flag;
//     fixer        types the label's value wherever the form is wrong or empty, and confirms every flag.
//
// Only the development and probe sets (labels) and the development manifest are read.
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { parseArgs } from 'node:util';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import { conclude, parseReply } from './pipeline.js';
import { CROP_TASKS, LOCATE_KEYS, parseBox } from './geometry.js';
import { startForm, decide, amountCents, EDITABLE } from './deposit.js';
import { numericCents } from './rules.js';
import { checkId, isPlainPaper } from './scoring.js';

const REPO = path.resolve(fileURLToPath(new URL('..', import.meta.url)));
const { values: args } = parseArgs({
  options: {
    today: { type: 'string', default: new Date().toISOString().slice(0, 10) },
    out: { type: 'string', default: path.join(REPO, 'runs', '11', 'replay') },
  },
});
const TODAY = new Date(`${args.today}T12:00:00Z`);
const jsonl = (file) => readFileSync(file, 'utf8').trim().split('\n').map((l) => JSON.parse(l));

function labels(set) {
  const out = new Map(jsonl(path.join(REPO, 'data', 'sets', set, 'labels.jsonl')).map((l) => [checkId(l), l]));
  if (set === 'development') {
    // The manifest is read for development only (brief 11's rules): every check must be in it.
    const manifest = readFileSync(path.join(REPO, 'data', 'manifests', 'development.csv'), 'utf8').trim().split('\n');
    const col = manifest[0].split(',').indexOf('position');
    const positions = new Set(manifest.slice(1).map((line) => Number(line.split(',')[col])));
    for (const [id, l] of out) if (l.unit.set !== set || !positions.has(l.unit.position)) throw new Error(`${id} is not in the manifest`);
  }
  return out;
}

const boxesOf = (text) => {
  const out = parseReply(text);
  return Object.fromEntries(LOCATE_KEYS.map((k) => [k, out == null ? null : parseBox(out[k])]));
};

// Report 08's Python run in mode D, step records per check, as training/evaluate07.fixed_reading reads them.
function probeReadings() {
  const steps = new Map();
  for (const r of jsonl(path.join(REPO, 'runs', '08', 'generate', 'new-adapter', 'probes.jsonl'))) {
    if (!steps.has(r.id)) steps.set(r.id, {});
    steps.get(r.id)[r.step] = r;
  }
  return [...steps].map(([id, s]) => {
    const turned = s['D:orient'].upside_down;
    return {
      id,
      fullText: (turned ? s['D:full'] : s.full).output,
      boxes: boxesOf((turned ? s['D:locate'] : s.locate).output),
      cropTexts: Object.fromEntries(Object.keys(CROP_TASKS).map((t) => [t, s[`D:${t}`].output ?? null])),
    };
  });
}

// Brief 10's Node.js run over development: every reply as text, and the boxes the crops were cut from.
function developmentReadings() {
  return jsonl(path.join(REPO, 'runs', '10', 'node', 'development.jsonl')).map((r) => ({
    id: r.id,
    fullText: r.turned ? r.replies.full_turned : r.replies.full,
    boxes: r.turned ? r.boxes.turned : r.boxes.photo,
    cropTexts: Object.fromEntries(Object.keys(CROP_TASKS).map((t) => [t, r.replies[t] ?? null])),
    recorded: r,
  }));
}

// ------------------------------------------------------------------ the customers

const fold = (s) => (s ?? '').split(/\s+/).filter(Boolean).join(' ').toLowerCase();
const cents = (c) => (c / 100).toFixed(2);

// What the check says, as a customer would type each field from it.
function truth(label) {
  return {
    routing_number: label.routing_number ?? '',
    account_number: label.account_number ?? '',
    check_number: label.check_number ?? '',
    amount: label.amount_cents == null ? '' : cents(label.amount_cents),
    date: label.date_iso ?? '',
    payee: label.payee ?? '',
    memo: label.memo ?? '',
  };
}

// Whether the form's value for a field is what the check says (folded for the payee and memo, by
// value for the amount and date, digits for the account number).
function right(field, value, want) {
  if (field === 'amount') return value === '' ? want === '' : amountCents(value) === amountCents(want);
  if (field === 'payee' || field === 'memo') return fold(value) === fold(want);
  if (field === 'account_number') return value.replace(/[ -]/g, '') === want.replace(/[ -]/g, '');
  return value === want;
}

function submit(start, reading, values) {
  const options = { today: TODAY };
  const confirmations = decide(start, reading, { values }, options).flags.map((f) => f.code);
  return decide(start, reading, { values, confirmations }, options);
}

function play(reading, start, label, customer, set) {
  const want = truth(label);
  const values = { ...start.values };
  const fixed = {};
  if (set === 'probes' && values.amount === '') {
    const figures = numericCents(label.amount_numeric);
    values.amount = figures == null ? '' : cents(figures);
    fixed.amount = 'typed the figures';
  }
  if (customer === 'fixer') {
    for (const field of EDITABLE) {
      if (fixed[field] || right(field, values[field], want[field])) continue;
      fixed[field] = values[field] === '' ? 'empty' : 'wrong';
      values[field] = want[field];
    }
  }
  const result = submit(start, reading, values);
  return {
    status: result.status,
    errors: result.errors.map((e) => e.code),
    flags: result.flags.map((f) => f.code),
    edits: result.edits.map((e) => e.field),
    fixed,
    values: result.values,
    // Whether the submitted bank numbers and amount are the check's own.
    correct: {
      routing_number: right('routing_number', result.values.routing_number, want.routing_number),
      account_number: right('account_number', result.values.account_number, want.account_number),
      amount: amountCents(result.values.amount) != null && amountCents(result.values.amount) === label.amount_cents,
    },
  };
}

// ------------------------------------------------------------------ tables

const count = (rows, f) => rows.filter(f).length;
const tally = (items) => Object.entries(items.reduce((m, k) => ({ ...m, [k]: (m[k] ?? 0) + 1 }), {})).sort((a, b) => b[1] - a[1]);

function summarise(rows, customer) {
  const out = {};
  for (const [name, chosen] of [['all', rows], ['standard', rows.filter((r) => !r.plain)], ['plain paper', rows.filter((r) => r.plain)]]) {
    if (!chosen.length) continue;
    const c = chosen.map((r) => r[customer]);
    const accepted = c.filter((x) => x.status === 'accepted');
    out[name] = {
      checks: chosen.length,
      refused: count(c, (x) => x.status === 'refused'),
      held: count(c, (x) => x.status === 'held'),
      accepted: accepted.length,
      'accepted with routing wrong': count(accepted, (x) => !x.correct.routing_number),
      'accepted with account wrong': count(accepted, (x) => !x.correct.account_number),
      'accepted with amount wrong': count(accepted, (x) => !x.correct.amount),
      'errors (checks refused for each)': Object.fromEntries(tally(c.filter((x) => x.status === 'refused').flatMap((x) => [...new Set(x.errors)]))),
      'flags (checks raising each)': Object.fromEntries(tally(c.flatMap((x) => x.flags))),
      'fields fixed (empty, wrong)': Object.fromEntries(EDITABLE.map((f) => [f, [count(c, (x) => x.fixed[f] === 'empty'), count(c, (x) => x.fixed[f] === 'wrong')]])
        .filter(([, [e, w]]) => e || w)),
      'fields typed (the figures)': count(c, (x) => x.fixed.amount === 'typed the figures'),
    };
  }
  return out;
}

function run(set, readings, lab) {
  const rows = readings.map((r) => {
    const label = lab.get(r.id);
    if (!label) throw new Error(`no label for ${r.id}`);
    const reading = conclude({ fullText: r.fullText, cropTexts: r.cropTexts, boxes: r.boxes, today: TODAY });
    if (r.recorded) {
      // The replay must serve what brief 10's run served.
      for (const k of ['fields', 'bank', 'kept', 'whole_reading_valid']) {
        if (JSON.stringify(reading[k]) !== JSON.stringify(r.recorded[k])) throw new Error(`${r.id}: ${k} differs from the recorded run`);
      }
    }
    const start = startForm(reading, { today: TODAY });
    return {
      id: r.id,
      plain: isPlainPaper(label),
      mismatch: label.mismatch,
      reader_decision: reading.decision,
      start: { values: start.values, empty: Object.fromEntries(Object.entries(start.empty).map(([k, v]) => [k, v.code])) },
      read: { figures: reading.fields.amount_numeric, words: reading.fields.amount_written },
      label: { figures: label.amount_numeric, words: label.amount_written, amount_cents: label.amount_cents },
      'as-filled': play(reading, start, label, 'as-filled', set),
      fixer: play(reading, start, label, 'fixer', set),
    };
  });
  const empty = Object.fromEntries(EDITABLE.map((f) => [f, Object.fromEntries(tally(rows.filter((r) => r.start.empty[f]).map((r) => r.start.empty[f])))]));
  return {
    rows,
    summary: { set, today: args.today, checks: rows.length, 'as-filled': summarise(rows, 'as-filled'), fixer: summarise(rows, 'fixer'), 'empty at start (reason: checks)': empty },
  };
}

mkdirSync(args.out, { recursive: true });
for (const [set, readings] of [['probes', probeReadings()], ['development', developmentReadings()]]) {
  const { rows, summary } = run(set, readings, labels(set));
  writeFileSync(path.join(args.out, `${set}.jsonl`), rows.map((r) => JSON.stringify(r)).join('\n') + '\n');
  writeFileSync(path.join(args.out, `${set}.summary.json`), `${JSON.stringify(summary, null, 1)}\n`);
  console.log(`\n# ${set}: ${rows.length} checks`);
  for (const customer of ['as-filled', 'fixer']) {
    console.log(`\n## ${customer}`);
    console.log(JSON.stringify(summary[customer], null, 1));
  }
  console.log('\n## empty at start');
  console.log(JSON.stringify(summary['empty at start (reason: checks)'], null, 1));
}
