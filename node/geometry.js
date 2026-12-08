// Boxes, crop rectangles and the upside-down rule of the fixed reading (report 07's mode D).
// A line-for-line port of training/crops.py and training/reading.py: test/geometry.test.js holds
// every number to a fixture Python writes (python -m training.geometry_fixture).
import { readFileSync } from 'node:fs';

// The numbers Python and Node.js share (brief 10): margins, shrink steps, crop size, token limits.
export const READING = JSON.parse(readFileSync(new URL('./reading.json', import.meta.url), 'utf8'));

export const LOCATE_KEYS = ['micr_line', 'amount_numeric', 'amount_written'];
// Crop task -> the box it is cut from and the fields its answer holds.
export const CROP_TASKS = {
  micr_crop: ['micr_line', ['routing_number', 'account_number', 'check_number']],
  amount_numeric_crop: ['amount_numeric', ['amount_numeric']],
  amount_written_crop: ['amount_written', ['amount_written']],
};
export const OTHER_AMOUNT = { amount_numeric: 'amount_written', amount_written: 'amount_numeric' };

const pySum = (values) => values.reduce((s, v) => s + v, 0);
export const READING_MARGIN = [pySum(READING.crop_margin_x) / 2, pySum(READING.crop_margin_y) / 2];
export const CROP_PIXELS = READING.crop_tokens * READING.token_side_px * READING.token_side_px;

// Python's round(): halves go to the even number (Math.round sends them up).
export function pyRound(x) {
  const f = Math.floor(x);
  const d = x - f;
  if (d !== 0.5) return d < 0.5 ? f : f + 1;
  return f % 2 === 0 ? f : f + 1;
}

// A model's box as four whole numbers in [0, 1000] with x1 < x2 and y1 < y2, else null.
export function parseBox(value) {
  if (!Array.isArray(value) || value.length !== 4) return null;
  if (!value.every((v) => typeof v === 'number')) return null;
  const [x0, y0, x1, y1] = value;
  if (!(x0 >= 0 && x0 < x1 && x1 <= 1000 && y0 >= 0 && y0 < y1 && y1 <= 1000)) return null;
  return value.map(pyRound);
}

export function fromThousandths(box, [w, h]) {
  return [box[0] / 1000 * w, box[1] / 1000 * h, box[2] / 1000 * w, box[3] / 1000 * h];
}

// box widened by [left, top, right, bottom] margins in box heights, clamped to the image.
function expand([x0, y0, x1, y1], [left, top, right, bottom], [wImg, hImg]) {
  const h = Math.max(1.0, y1 - y0);
  return [Math.max(0.0, x0 - left * h), Math.max(0.0, y0 - top * h), Math.min(wImg, x1 + right * h),
    Math.min(hImg, y1 + bottom * h)];
}

export function readingRect(box, size) {
  const [mx, my] = READING_MARGIN;
  return expand(box, [mx, my, mx, my], size);
}

// Separating axes, as crops.overlaps: whether an upright rectangle and a convex quad share any area.
function axes(poly) {
  return poly.map(([x, y], i) => {
    const [nx, ny] = poly[(i + 1) % poly.length];
    return [-(ny - y), nx - x];
  });
}

export function overlaps([x0, y0, x1, y1], quad) {
  if (quad == null) return false;
  const a = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
  const project = (poly, [ax, ay]) => poly.map(([x, y]) => x * ax + y * ay);
  for (const axis of [...axes(a), ...axes(quad)]) {
    if (axis[0] === 0 && axis[1] === 0) continue;
    const pa = project(a, axis);
    const pb = project(quad, axis);
    if (Math.max(...pa) <= Math.min(...pb) || Math.max(...pb) <= Math.min(...pa)) return false;
  }
  return true;
}

// The reading crop kept clear of the other amount by training's shrink rule: [rect, factor], with
// factor null (and the bare box) when even the bare box reaches the other amount.
export function clearReadingRect(box, other, size) {
  const [mx, my] = READING_MARGIN;
  const quad = other == null ? null
    : [[other[0], other[1]], [other[2], other[1]], [other[2], other[3]], [other[0], other[3]]];
  let rect;
  for (const f of READING.shrink_steps) {
    rect = expand(box, [mx * f, my * f, mx * f, my * f], size);
    if (!overlaps(rect, quad)) return [rect, f];
  }
  return [rect, null];
}

// {locate key: [crop rectangle, shrink factor] or null} for boxes in thousandths.
export function readingRects(boxes, size) {
  const px = Object.fromEntries(LOCATE_KEYS.map((k) => [k, boxes[k] == null ? null : fromThousandths(boxes[k], size)]));
  return Object.fromEntries(LOCATE_KEYS.map((k) => {
    if (px[k] == null) return [k, null];
    if (k in OTHER_AMOUNT) return [k, clearReadingRect(px[k], px[OTHER_AMOUNT[k]], size)];
    return [k, [readingRect(px[k], size), 1.0]];
  }));
}

const centre = (b) => [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2];

// [upside down, the rule that decided]: the MICR line above the amounts, or on plain paper the
// figures left of the written amount; [false, null] when neither rule applies.
export function upsideDown(boxes) {
  const [micr, fig, words] = LOCATE_KEYS.map((k) => boxes[k] ?? null);
  const amounts = [fig, words].filter((b) => b != null);
  if (micr != null && amounts.length) return [centre(micr)[1] < Math.min(...amounts.map((b) => centre(b)[1])), 'micr'];
  if (fig != null && words != null) return [centre(fig)[0] < centre(words)[0], 'amounts'];
  return [false, null];
}

// How much a crop of this size is scaled: to about CROP_PIXELS, at most max_upscale times.
export function scaleFor(width, height) {
  return Math.min(READING.max_upscale, Math.sqrt(CROP_PIXELS / Math.max(1.0, width * height)));
}

// What crops.cut does with a rectangle: the whole-pixel region cut, the scale and the size it is
// scaled to; null when the region is narrower or lower than min_side_px.
export function cutPlan(rect) {
  const [x0, y0, x1, y1] = rect.map(pyRound);
  const width = x1 - x0;
  const height = y1 - y0;
  if (width < READING.min_side_px || height < READING.min_side_px) return null;
  const scale = scaleFor(width, height);
  return {
    left: x0, top: y0, width, height, scale,
    outWidth: Math.max(1, pyRound(width * scale)), outHeight: Math.max(1, pyRound(height * scale)),
  };
}

// A pixel box after the photo is turned by 180 degrees.
export function turned([x0, y0, x1, y1], [w, h]) {
  return [w - x1, h - y1, w - x0, h - y0];
}
