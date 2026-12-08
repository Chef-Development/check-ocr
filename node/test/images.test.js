import test from 'node:test';
import assert from 'node:assert/strict';
import sharp from 'sharp';
import { decode, cutPng, turn180 } from '../images.js';
import { cutPlan } from '../geometry.js';

const flat = async (width, height, background) =>
  decode(await sharp({ create: { width, height, channels: 3, background } }).png().toBuffer());
const pixels = async (png) => sharp(png).raw().toBuffer({ resolveWithObject: true });

test('an enlarged crop has the planned size and no dark border', async () => {
  const img = await flat(400, 200, { r: 90, g: 140, b: 200 });
  const plan = cutPlan([10, 20, 110, 60]);
  assert.ok(plan.scale > 1);
  const { data, info } = await pixels(await cutPng(img, plan));
  assert.deepEqual([info.width, info.height], [plan.outWidth, plan.outHeight]);
  for (let i = 0; i < data.length; i += 3) assert.deepEqual([data[i], data[i + 1], data[i + 2]], [90, 140, 200], `pixel ${i / 3}`);
});

test('a reduced crop has the planned size', async () => {
  const img = await flat(1400, 900, { r: 10, g: 20, b: 30 });
  const plan = cutPlan([0, 0, 1400, 900]);
  assert.ok(plan.scale < 1);
  const { info } = await pixels(await cutPng(img, plan));
  assert.deepEqual([info.width, info.height], [plan.outWidth, plan.outHeight]);
});

test('turning twice gives the photo back', async () => {
  const bytes = await sharp({ create: { width: 7, height: 5, channels: 3, background: '#fff' } })
    .composite([{ input: { create: { width: 2, height: 1, channels: 3, background: '#f00' } }, left: 0, top: 0 }])
    .png().toBuffer();
  const img = await decode(bytes);
  const once = await turn180(img);
  assert.notDeepEqual(once.data, img.data);
  assert.deepEqual((await turn180(once)).data, img.data);
});
