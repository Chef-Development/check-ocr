// Reads every check of a set through the running pipeline, one at a time, and scores it with
// training/scoring.py's definitions (brief 10).
//
//   node node/evaluate.js --set development [--model-url http://127.0.0.1:8080/v1] [--out runs/10/node]
//                         [--limit N] [--save-images]
//
// Only the development set and its manifest are read. Writes <out>/<set>.jsonl (one line per check:
// the reading, its scores and timings) and <out>/<set>.summary.json, and prints the tables.
// --save-images also writes every crop sent to the model as <out>/images/<check>.<task>.png and the
// SHA-256 of each decoded photo's RGB pixels, for comparing sharp with PIL (training/parity10.py).
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { parseArgs } from 'node:util';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import { createReader } from './pipeline.js';
import { scoreFull, isPlainPaper, checkId } from './scoring.js';
import { decode } from './images.js';

const REPO = path.resolve(fileURLToPath(new URL('..', import.meta.url)));
const ALLOWED = ['development'];
const MEASURES = [
  ['primary', 'Primary: routing, account and amount'], ['routing_number', 'Routing number (exact)'],
  ['account_number', 'Account number (exact)'], ['check_number', 'Check number (exact)'],
  ['amount', 'Amount (words, else figures)'], ['amount_numeric', 'Figures, by value'],
  ['amount_written', 'Words, by value'], ['date', 'Date, by value'], ['payee', 'Payee (folded)'],
  ['invalid', 'Invalid output'],
];
const STEPS = ['decode', 'full', 'locate', 'turn', 'full_turned', 'locate_turned', 'cut', 'micr_crop',
  'amount_numeric_crop', 'amount_written_crop', 'total'];

const { values: args } = parseArgs({
  options: {
    set: { type: 'string' },
    'model-url': { type: 'string', default: process.env.MODEL_URL ?? 'http://127.0.0.1:8080/v1' },
    out: { type: 'string', default: path.join(REPO, 'runs', '10', 'node') },
    limit: { type: 'string' },
    'save-images': { type: 'boolean', default: false },
  },
});
if (!ALLOWED.includes(args.set)) {
  console.error(`--set must be one of ${ALLOWED.join(', ')} (no other set is read in this brief)`);
  process.exit(2);
}

function loadSet(name) {
  const manifest = readFileSync(path.join(REPO, 'data', 'manifests', `${name}.csv`), 'utf8').trim().split('\n');
  const header = manifest[0].split(',');
  const positions = new Set(manifest.slice(1).map((line) => Number(line.split(',')[header.indexOf('position')])));
  const folder = path.join(REPO, 'data', 'sets', name);
  const labels = readFileSync(path.join(folder, 'labels.jsonl'), 'utf8').trim().split('\n').map((l) => JSON.parse(l));
  for (const lab of labels) {
    if (lab.unit.set !== name || !positions.has(lab.unit.position)) throw new Error(`${checkId(lab)} is not in the ${name} manifest`);
    lab.id = checkId(lab);
    lab.image = path.join(folder, `${lab.id}.jpg`);
  }
  return labels;
}

const pct = ([c, n]) => (n ? `${(100 * c / n).toFixed(1)}% (${c}/${n})` : 'n/a');
const group = (lab) => (isPlainPaper(lab) ? 'plain paper' : 'standard');

function summarise(rows) {
  const out = { by_group: {}, accept: {}, timings_ms: {} };
  for (const g of ['standard', 'plain paper']) {
    const chosen = rows.filter((r) => r.group === g);
    out.by_group[g] = Object.fromEntries(MEASURES.map(([k]) => [k, [chosen.filter((r) => r.scores[k]).length, chosen.length]]));
  }
  const standard = rows.filter((r) => r.group === 'standard');
  // The accept decision (decision 6), compared with Python; decision 9's outcomes are counted below.
  const passes = standard.filter((r) => !r.reasons.length);
  const reasons = {};
  for (const r of standard) for (const w of r.reasons) reasons[w] = (reasons[w] ?? 0) + 1;
  out.accept = {
    checks: standard.length,
    pass: passes.length,
    'pass, primary right': passes.filter((r) => r.scores.primary).length,
    'pass, routing wrong': passes.filter((r) => !r.scores.routing_number).length,
    'pass, account wrong': passes.filter((r) => !r.scores.account_number).length,
    'pass, amount wrong': passes.filter((r) => !r.scores.amount).length,
    'plain paper passes': rows.filter((r) => r.group === 'plain paper' && !r.reasons.length).length,
    not_passed_because: reasons,
  };
  out.outcomes = {};
  for (const g of ['standard', 'plain paper']) {
    const counts = { pass: 0, review: 0, reject: 0 };
    for (const r of rows.filter((x) => x.group === g)) counts[r.decision] += 1;
    out.outcomes[g] = counts;
  }
  out.rejected_because = {};
  for (const r of rows) for (const w of r.reject) out.rejected_because[w] = (out.rejected_because[w] ?? 0) + 1;
  for (const s of STEPS) {
    const vals = rows.map((r) => r.timings_ms[s] ?? 0);
    out.timings_ms[s] = vals.reduce((a, b) => a + b, 0) / rows.length;
  }
  out.turned = rows.filter((r) => r.turned).length;
  out.bank_rule = rows.filter((r) => r.bank.before_rule).map((r) => r.id);
  out.checks = rows.length;
  return out;
}

function table(title, head, rows) {
  return [`**${title}**`, '', `| ${head.join(' | ')} |`, `|${head.map(() => '---').join('|')}|`,
    ...rows.map((r) => `| ${r.join(' | ')} |`), ''].join('\n');
}

async function main() {
  let labels = loadSet(args.set);
  if (args.limit) labels = labels.slice(0, Number(args.limit));
  const readCheck = createReader({ modelUrl: args['model-url'] });
  mkdirSync(args.out, { recursive: true });
  const rows = [];
  const lines = [];
  const t0 = performance.now();
  for (const [i, lab] of labels.entries()) {
    const bytes = readFileSync(lab.image);
    const result = await readCheck(bytes, { crops: args['save-images'] });
    const scores = scoreFull(lab, result.whole_reading_valid ? result.fields : null);
    const row = {
      id: lab.id, group: group(lab), decision: result.decision, reasons: result.review_reasons.map((r) => r.code),
      reject: result.decision === 'reject' ? result.reasons.map((r) => r.code) : [],
      fields: result.fields, bank: result.bank, kept: result.kept, turned: result.turned, turn_rule: result.turn_rule,
      boxes: result.boxes, crops: result.crops, replies: result.replies, problems: result.problems,
      whole_reading_valid: result.whole_reading_valid, scores, timings_ms: result.timings_ms,
    };
    if (args['save-images']) {
      mkdirSync(path.join(args.out, 'images'), { recursive: true });
      for (const [task, c] of Object.entries(result.crops)) {
        if (!c.image) continue;
        writeFileSync(path.join(args.out, 'images', `${lab.id}.${task}.png`), Buffer.from(c.image.split(',')[1], 'base64'));
        delete c.image;
      }
      row.decoded_sha256 = createHash('sha256').update((await decode(bytes)).data).digest('hex');
    }
    rows.push(row);
    lines.push(JSON.stringify(row));
    if ((i + 1) % 10 === 0 || i + 1 === labels.length) {
      console.error(`${i + 1}/${labels.length} checks, ${((performance.now() - t0) / 1000).toFixed(0)} s`);
    }
  }
  writeFileSync(path.join(args.out, `${args.set}.jsonl`), lines.join('\n') + '\n');
  const summary = summarise(rows);
  summary.seconds_total = (performance.now() - t0) / 1000;
  writeFileSync(path.join(args.out, `${args.set}.summary.json`), JSON.stringify(summary, null, 1));

  const md = [];
  md.push(table('Node.js, mode D', ['Measure', 'Standard', 'Plain paper'],
    MEASURES.map(([k, name]) => [name, pct(summary.by_group.standard[k]), pct(summary.by_group['plain paper'][k])])));
  const a = summary.accept;
  md.push(table('Outcomes (decision 9)', ['Outcome', 'Standard', 'Plain paper'],
    ['pass', 'review', 'reject'].map((k) => [k, String(summary.outcomes.standard[k]), String(summary.outcomes['plain paper'][k])])));
  md.push(table('Accept decision, standard checks', ['', 'Checks'],
    Object.entries(a).filter(([k]) => k !== 'not_passed_because').map(([k, v]) => [k, String(v)])));
  md.push(table('Not passed because (standard checks)', ['Reason', 'Checks'],
    Object.entries(a.not_passed_because).sort((x, y) => y[1] - x[1]).map(([k, v]) => [k, String(v)])));
  md.push(table('Seconds per check, by step', ['Step', 'Seconds'],
    STEPS.map((s) => [s, (summary.timings_ms[s] / 1000).toFixed(3)])));
  console.log(md.join('\n'));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
