import { readFileSync } from 'node:fs';
import {
  accept, bankReadings, bankSource, BANK_FIELDS, REASONS, numericCents, writtenCents, rejectReasons, outcome,
} from './rules.js';
import {
  READING, LOCATE_KEYS, CROP_TASKS, parseBox, readingRects, upsideDown, cutPlan, turned,
} from './geometry.js';
import { decode, orient, turn180, toPng, cutPng, dataUrl, sniff } from './images.js';

const TEXT_FIELDS = [
  'routing_number', 'account_number', 'check_number', 'amount_numeric', 'amount_written',
  'date', 'payee', 'payer_name', 'payer_address', 'bank_name', 'memo',
];
export const FIELDS = [...TEXT_FIELDS, 'signature_present'];
const nullableText = { anyOf: [{ type: 'string' }, { type: 'null' }] };
const objectOf = (properties) => ({
  type: 'object', additionalProperties: false, properties, required: Object.keys(properties),
});
// training/examples.py reads the key order from TEXT_FIELDS and this schema.
export const SCHEMA = {
  type: 'object',
  additionalProperties: false,
  properties: {
    ...Object.fromEntries(TEXT_FIELDS.map((name) => [name, nullableText])),
    signature_present: { type: 'boolean' },
  },
  required: [...TEXT_FIELDS, 'signature_present'],
};
const BOX = { anyOf: [{ type: 'array', items: { type: 'integer' }, minItems: 4, maxItems: 4 }, { type: 'null' }] };
// What each task's answer looks like. A server that can constrain its output may use them; ours
// cannot, so every answer is checked here all the same.
export const SCHEMAS = {
  full: SCHEMA,
  locate: objectOf(Object.fromEntries(LOCATE_KEYS.map((k) => [k, BOX]))),
  ...Object.fromEntries(Object.entries(CROP_TASKS).map(([task, [, names]]) => [
    task, objectOf(Object.fromEntries(names.map((n) => [n, nullableText])))])),
};
// Training reads the same file, so the model is served the prompts it was trained on.
export const PROMPTS = JSON.parse(readFileSync(new URL('./prompts.json', import.meta.url), 'utf8'));

// The reply as an object, or null when it is not exactly one JSON object (scoring.parse).
export function parseReply(text) {
  if (typeof text !== 'string') return null;
  try {
    const v = JSON.parse(text);
    return v !== null && typeof v === 'object' && !Array.isArray(v) ? v : null;
  } catch {
    return null;
  }
}

// reading.merge: the whole-photo reading with the crop readings put in. cropTexts holds each crop
// task's reply, or null when there was no box to cut. Returns [fields or null, {field: why kept}].
export function merge(full, cropTexts) {
  const fields = full == null ? null : { ...full };
  const kept = {};
  for (const [task, [, names]] of Object.entries(CROP_TASKS)) {
    const text = cropTexts[task];
    const crop = text == null ? null : parseReply(text);
    for (const name of names) {
      if (text == null) kept[name] = 'no box';
      else if (crop == null) kept[name] = 'crop reading invalid';
      else if (crop[name] == null) kept[name] = 'crop reading null';
      else if (fields != null) fields[name] = crop[name];
    }
  }
  return [fields, kept];
}

// The twelve fields as served: each a string or null (signature_present true or false). A value of
// the wrong type is served as null and named in `problems`; the decision reads it the same either way.
function served(fields, problems) {
  return Object.fromEntries(FIELDS.map((name) => {
    const v = fields == null ? null : fields[name] ?? null;
    const ok = name === 'signature_present' ? typeof v === 'boolean' : v === null || typeof v === 'string';
    if (!ok) problems.push(`${name} came back as ${JSON.stringify(v)}, served as null`);
    return [name, ok ? v : null];
  }));
}

const STEP_NAMES = {
  full: 'whole-photo', locate: 'locate', full_turned: 'turned whole-photo', locate_turned: 'turned locate',
  micr_crop: 'MICR crop', amount_numeric_crop: 'figures crop', amount_written_crop: 'words crop',
};

// Everything after the model has answered, as one pure function: the merge, the served fields, both
// readings of the bank numbers, decision 5 and the decision. readCheck calls it, and so do the
// replays of recorded readings (deposit-replay.js), so they run the same merge and rules.
//   fullText: the whole-photo reply served (the turned photo's, when it was turned);
//   cropTexts: each crop task's reply, or null when there was no box to cut;
//   boxes: the locate boxes of the photo read (parsed), micr_line null when none was found;
//   replies: {step: {text, finish, repeated}}, for the problems list (optional).
export function conclude({ fullText, cropTexts, boxes, replies = {}, accountLengths = {}, today = new Date() }) {
  // The served fields, both readings of the bank numbers, and decision 5.
  const full = parseReply(fullText);
  const [merged, kept] = merge(full, cropTexts);
  const micr = cropTexts.micr_crop == null ? null : parseReply(cropTexts.micr_crop);
  const bank = bankReadings(full, micr);
  const source = bankSource(bank);
  let beforeRule = null;
  if (source && merged != null) {
    beforeRule = Object.fromEntries(BANK_FIELDS.map((name) => [name, merged[name] ?? null]));
    for (const name of BANK_FIELDS) merged[name] = bank[name][source];
  }
  const problems = [];
  const fields = served(merged, problems);
  for (const [name, r] of Object.entries(replies)) {
    if (parseReply(r.text) == null) problems.push(`the ${STEP_NAMES[name]} reply is not a JSON object`);
    if (r.finish === 'length') problems.push(`the ${STEP_NAMES[name]} reply was cut off at its token limit`);
    if (r.repeated) problems.push(`the ${STEP_NAMES[name]} reply was stopped for repeating itself`);
  }

  // The decision: training/reading.py's accept, then decision 9. A whole-photo reply that is not
  // JSON served nothing, which says nothing about the check: it goes to review, never to reject.
  const noMicrLine = boxes.micr_line == null;
  const why = accept(fields, bank, noMicrLine, today);
  const reject = full == null ? [] : rejectReasons(fields, accountLengths);
  const decision = outcome(reject, why);
  const words = (codes) => codes.map((code) => ({ code, text: REASONS[code] }));
  return {
    decision,
    reasons: words(decision === 'reject' ? reject : why),
    review_reasons: words(why),
    fields,
    amounts: { figures_cents: numericCents(fields.amount_numeric), words_cents: writtenCents(fields.amount_written) },
    bank: {
      ...bank,
      served_from: source ?? (kept.routing_number ? 'whole' : 'crop'),
      rule: source ? `the routing readings differ and only the ${source === 'whole' ? 'whole-photo' : 'crop'} reading passes its check digit` : null,
      before_rule: beforeRule,
    },
    whole_reading_valid: full != null,
    micr_line_found: !noMicrLine,
    kept,
    problems,
  };
}

const ms = (t0) => Math.round((performance.now() - t0) * 10) / 10;

// The demo server and the evaluation tool both read checks through this one function.
// accountLengths (decision 9): routing number -> the account lengths that bank uses; empty by default.
export function createReader({ modelUrl, model, timeoutMs = 120_000, accountLengths = {} }) {
  const call = (path, init) => fetch(`${modelUrl}${path}`, { ...init, signal: AbortSignal.timeout(timeoutMs) });

  async function ask(task, url) {
    model ??= (await (await call('/models')).json()).data[0].id;
    const res = await call('/chat/completions', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({
        model,
        temperature: 0,
        max_tokens: READING.max_tokens[task],
        response_format: { type: 'json_schema', json_schema: { name: task, strict: true, schema: SCHEMAS[task] } },
        messages: [{ role: 'user', content: [{ type: 'image_url', image_url: { url } }, { type: 'text', text: PROMPTS[task] }] }],
      }),
    });
    if (!res.ok) {
      const detail = await res.text().catch(() => '');
      throw new Error(`model server answered ${res.status} to ${task}: ${detail.slice(0, 300)}`);
    }
    const out = await res.json();
    const choice = out.choices?.[0];
    if (typeof choice?.message?.content !== 'string') throw new Error(`model server sent no text for ${task}`);
    return { text: choice.message.content, finish: choice.finish_reason ?? null, repeated: choice.repeated === true };
  }

  // readCheck(image): image is the photo's bytes or a data URL. Report 07's mode D, step for step.
  // With photo: true the result also holds the photo as read (`photo`: bytes and type), which is not
  // JSON: the server stores it and takes it out before answering.
  return async function readCheck(image, { crops: keepCrops = false, photo: keepPhoto = false, accountLengths: lengths = accountLengths } = {}) {
    const t0 = performance.now();
    const timings = {};
    const replies = {};
    const step = async (name, task, url) => {
      const t = performance.now();
      const r = await ask(task, url);
      timings[name] = ms(t);
      replies[name] = r;
      return r.text;
    };

    let bytes = image;
    let photoUrl;
    if (typeof image === 'string') {
      const m = image.match(/^data:(image\/[a-z0-9.+-]+);base64,(.*)$/is);
      if (!m) throw Object.assign(new Error('the image must be a base64 data URL'), { status: 400 });
      bytes = Buffer.from(m[2], 'base64');
      photoUrl = image;
    }
    let type = sniff(bytes);
    if (!type) throw Object.assign(new Error('the photo is not a JPEG, PNG or WebP image'), { status: 400 });
    let t = performance.now();
    let photo;
    let orientation;
    try {
      // Brief 11, decision 9: a photo's EXIF orientation is applied before anything else. The turned
      // pixels go on as PNG; a photo with no orientation to apply goes as it came.
      orientation = await orient(bytes);
      if (orientation.turned) {
        bytes = orientation.bytes;
        type = 'image/png';
        photoUrl = dataUrl(bytes, type);
      }
      photo = await decode(bytes);
    } catch (err) {
      throw Object.assign(new Error(`the photo cannot be decoded: ${err.message}`), { status: 400 });
    }
    photoUrl ??= dataUrl(bytes, type);
    timings.decode = ms(t);
    const size = [photo.width, photo.height];

    // 1. The whole photo, then 2. locate.
    let fullText = await step('full', 'full', photoUrl);
    let locateText = await step('locate', 'locate', photoUrl);
    const locate = (text) => {
      const out = parseReply(text);
      return [Object.fromEntries(LOCATE_KEYS.map((k) => [k, out == null ? null : parseBox(out[k])])), out != null];
    };
    let [boxes, locateValid] = locate(locateText);
    const found = { photo: boxes };
    const [isUpsideDown, turnRule] = upsideDown(boxes);

    // An upside-down photo is turned by 180 degrees and read again from the start, once.
    if (isUpsideDown) {
      t = performance.now();
      photo = await turn180(photo);
      const url = dataUrl(await toPng(photo));
      timings.turn = ms(t);
      fullText = await step('full_turned', 'full', url);
      locateText = await step('locate_turned', 'locate', url);
      [boxes, locateValid] = locate(locateText);
      found.turned = boxes;
    }

    // 3. The three crops, each amount kept clear of the model's box for the other amount.
    const rects = readingRects(boxes, size);
    const cropTexts = {};
    const crops = {};
    timings.cut = 0;
    for (const [task, [key]] of Object.entries(CROP_TASKS)) {
      const plan = rects[key] && cutPlan(rects[key][0]);
      crops[task] = {
        rect: rects[key]?.[0] ?? null, shrink: rects[key]?.[1] ?? null, size: plan ? [plan.outWidth, plan.outHeight] : null,
      };
      if (!plan) {
        cropTexts[task] = null;
        continue;
      }
      t = performance.now();
      const png = await cutPng(photo, plan);
      timings.cut += ms(t);
      const url = dataUrl(png);
      if (keepCrops) crops[task].image = url;
      cropTexts[task] = await step(task, task, url);
      crops[task].reply = cropTexts[task];
    }
    timings.cut = Math.round(timings.cut * 10) / 10;

    const concluded = conclude({ fullText, cropTexts, boxes, replies, accountLengths: lengths });
    return {
      ...concluded,
      model,
      orientation: { exif: orientation.orientation, applied: orientation.turned },
      turned: isUpsideDown,
      turn_rule: turnRule,
      image_size: size,
      boxes: found,
      boxes_on_photo: Object.fromEntries(LOCATE_KEYS.map((k) => {
        const b = boxes[k];
        if (b == null) return [k, null];
        const px = [b[0] / 1000 * size[0], b[1] / 1000 * size[1], b[2] / 1000 * size[0], b[3] / 1000 * size[1]];
        return [k, isUpsideDown ? turned(px, size) : px];
      })),
      locate_valid: locateValid,
      crops,
      replies: Object.fromEntries(Object.entries(replies).map(([k, r]) => [k, r.text])),
      problems: concluded.problems,
      timings_ms: { ...timings, total: ms(t0) },
      ...(keepPhoto ? { photo: { bytes, type } } : {}),
    };
  };
}
