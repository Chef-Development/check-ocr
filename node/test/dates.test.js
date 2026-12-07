import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { isoDate } from '../rules.js';

// Dates in every format the check generator writes, including the two kept out of training
// (python -m checkgen.dates), in all three case styles.
const samples = JSON.parse(readFileSync(new URL('./fixtures/dates.json', import.meta.url), 'utf8'));
const TODAY = new Date(Date.UTC(2026, 11, 31));

test('the fixture covers the evaluation-only formats', () => {
  const unseen = new Set(samples.filter((s) => s.unseen_format).map((s) => s.format));
  assert.deepEqual([...unseen].sort(), ['dth month yyyy', 'mm.dd.yyyy']);
  assert.equal(new Set(samples.map((s) => s.format)).size, 14);
});

test('every date parses to the stored ISO date', () => {
  for (const s of samples) assert.equal(isoDate(s.text, TODAY), s.iso, `${s.format}: ${s.text}`);
});
