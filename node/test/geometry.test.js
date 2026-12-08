import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  READING, LOCATE_KEYS, parseBox, fromThousandths, readingRects, upsideDown, cutPlan, turned, pyRound,
} from '../geometry.js';

// Written by `python -m training.geometry_fixture`: random image sizes and model boxes, with
// everything Python's reading computes from them.
const fixture = JSON.parse(readFileSync(new URL('./fixtures/geometry.json', import.meta.url), 'utf8'));

test('the fixture was written from the same reading.json', () => {
  assert.deepEqual(fixture.reading, READING);
});

test('Python rounding', () => {
  assert.deepEqual([0.5, 1.5, 2.5, 3.5, 2.4999, 2.5001, 7].map(pyRound), [0, 2, 2, 4, 2, 3, 7]);
});

test('every number matches Python', () => {
  let checked = 0;
  for (const [i, c] of fixture.cases.entries()) {
    const at = `case ${i}`;
    const boxes = Object.fromEntries(LOCATE_KEYS.map((k) => [k, parseBox(c.raw[k])]));
    assert.deepEqual(boxes, c.boxes, `${at}: parsed boxes`);
    assert.deepEqual(upsideDown(boxes), [c.upside_down, c.rule], `${at}: upside down`);
    const rects = readingRects(boxes, c.size);
    for (const k of LOCATE_KEYS) {
      const want = c.crops[k];
      if (want == null) {
        assert.equal(rects[k], null, `${at} ${k}`);
        continue;
      }
      const px = fromThousandths(boxes[k], c.size);
      assert.deepEqual(px, want.pixels, `${at} ${k}: pixel box`);
      assert.deepEqual(rects[k], [want.rect, want.shrink], `${at} ${k}: rectangle and shrink factor`);
      const plan = cutPlan(rects[k][0]);
      if (want.cut == null) {
        assert.equal(plan, null, `${at} ${k}: too small to cut`);
      } else {
        assert.deepEqual([plan.left, plan.top, plan.left + plan.width, plan.top + plan.height], want.cut, `${at} ${k}: cut`);
        assert.equal(plan.scale, want.scale, `${at} ${k}: scale`);
        assert.deepEqual([plan.outWidth, plan.outHeight], want.scaled, `${at} ${k}: scaled size`);
      }
      assert.deepEqual(turned(px, c.size), want.turned, `${at} ${k}: turned box`);
      checked += 1;
    }
  }
  assert.ok(checked > 1000, `only ${checked} crops checked`);
});
