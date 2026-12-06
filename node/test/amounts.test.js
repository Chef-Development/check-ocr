import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { numericCents, writtenCents } from '../rules.js';

// 1,000 samples from the check generator's training sampler (python -m checkgen.amounts).
const samples = JSON.parse(readFileSync(new URL('./fixtures/amounts.json', import.meta.url), 'utf8'));
const KINDS = new Set(['digit_changed', 'digits_swapped', 'factor_of_ten', 'cents_differ']);

test('the fixture holds 1,000 samples with known mismatch kinds', () => {
  assert.equal(samples.length, 1000);
  for (const s of samples) assert.ok(s.mismatch === null || KINDS.has(s.mismatch), s.mismatch);
});

test('every consistent pair parses to the stored cents', () => {
  for (const s of samples.filter((x) => x.mismatch === null)) {
    assert.equal(numericCents(s.figures), s.cents, s.figures);
    assert.equal(writtenCents(s.words), s.cents, s.words);
  }
});

test('every mismatched pair disagrees, and the words carry the true amount', () => {
  for (const s of samples.filter((x) => x.mismatch !== null)) {
    const figures = numericCents(s.figures);
    const words = writtenCents(s.words);
    assert.equal(words, s.cents, s.words);
    assert.equal(figures, s.figures_cents, s.figures);
    assert.notEqual(figures, words, `${s.figures} / ${s.words}`);
  }
});
