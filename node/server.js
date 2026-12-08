import http from 'node:http';
import { readFile } from 'node:fs/promises';
import { fileURLToPath, pathToFileURL } from 'node:url';
import path from 'node:path';
import { createReader } from './pipeline.js';
import { startForm, decide } from './deposit.js';
import { readingStore, depositStore } from './store.js';

const MAX_PHOTO = 20 * 1024 * 1024;
const MAX_JSON = 64 * 1024;
const REPO = path.resolve(fileURLToPath(new URL('..', import.meta.url)));
const FILES = {
  '/': ['index.html', 'text/html; charset=utf-8'],
  '/app.js': ['app.js', 'text/javascript; charset=utf-8'],
};
// The page runs only its own script: text read from a check is inserted as text, and even if it
// were not, an inline script could not run.
const SECURITY = {
  'content-security-policy': "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
  'x-content-type-options': 'nosniff',
  'referrer-policy': 'no-referrer',
};

async function readBody(req, limit) {
  const chunks = [];
  let size = 0;
  for await (const chunk of req) {
    size += chunk.length;
    if (size > limit) throw Object.assign(new Error(limit === MAX_PHOTO ? 'image too large' : 'request too large'), { status: 413 });
    chunks.push(chunk);
  }
  return Buffer.concat(chunks);
}

function send(res, status, body, type = 'application/json') {
  res.writeHead(status, { 'content-type': type, 'cache-control': 'no-store', ...SECURITY });
  res.end(type === 'application/json' ? JSON.stringify(body) : body);
}

const unknownReading = {
  error: 'This photo’s reading has expired or does not exist. Upload the photo again.', code: 'reading_unknown',
};

// The page and the API:
//   POST /api/read      the photo (raw body, or JSON {"image": data URL}) -> the reading, its id and
//                       the form's starting values; the server keeps the reading and the photo;
//   GET  /api/readings/<id>/photo   the photo as read (EXIF orientation applied);
//   POST /api/validate  {reading_id, values, confirmations} -> errors, flags and edits; stores nothing;
//   POST /api/submit    the same -> 422 with the errors (nothing stored), or the deposit, accepted or held.
// accountLengths: routing number -> the account lengths that bank uses (brief 10, decision 9).
export function createApp(readCheck, {
  accountLengths = {}, depositsDir = path.join(REPO, 'data', 'deposits'), readingTtlMs, today = () => new Date(), log = () => {},
} = {}) {
  const readings = readingStore({ ttlMs: readingTtlMs });
  const deposits = depositStore(depositsDir);
  const judge = (entry, body) => decide(entry.form, entry.reading, body, { accountLengths, today: today() });
  const shape = (r) => ({ status: r.status, errors: r.errors, flags: r.flags, edits: r.edits });

  async function read(req, res) {
    const body = await readBody(req, MAX_PHOTO);
    let image = body;
    if (!(req.headers['content-type'] ?? '').startsWith('image/')) {
      let parsed;
      try {
        parsed = JSON.parse(body.toString());
      } catch {
        return send(res, 400, { error: 'send the photo as the body (content-type image/...) or as JSON {"image": data URL}' });
      }
      image = parsed?.image;
      if (typeof image !== 'string' || !image.startsWith('data:image/')) return send(res, 400, { error: 'expected an image' });
    }
    if (!image.length) return send(res, 400, { error: 'expected an image' });
    const started = performance.now();
    let result;
    try {
      result = await readCheck(image, { crops: true, photo: true, accountLengths });
    } catch (err) {
      if (err.status) return send(res, err.status, { error: err.message });
      const reason = err.name === 'TimeoutError' ? 'timed out' : err.cause?.code ?? err.message;
      return send(res, 502, { error: `the model server failed: ${reason}` });
    }
    const { photo, ...reading } = result;
    const form = startForm(reading, { accountLengths, today: today() });
    const { id, expires } = readings.add({ reading, photo, form });
    const check = shape(judge({ form, reading }, { values: form.values, confirmations: [] }));
    send(res, 200, { reading_id: id, expires, form, check, reading: { ...reading, seconds: (performance.now() - started) / 1000 } });
  }

  async function judged(req, res, submit) {
    let body;
    try {
      body = JSON.parse((await readBody(req, MAX_JSON)).toString());
    } catch (err) {
      if (err.status) throw err;
      return send(res, 400, { error: 'expected JSON {"reading_id", "values", "confirmations"}' });
    }
    const entry = readings.get(body?.reading_id);
    if (!entry) return send(res, 404, unknownReading);
    // Only the values and the confirmations are taken from the client; the reading is the server's own.
    const result = judge(entry, { values: body.values, confirmations: body.confirmations });
    if (!submit) return send(res, 200, shape(result));
    if (result.status === 'refused') return send(res, 422, shape(result));
    // One reading makes at most one deposit: it is held while its deposit is written, and removed after.
    if (entry.submitting) return send(res, 409, { error: 'This deposit is already being submitted.', code: 'reading_in_use' });
    entry.submitting = true;
    let saved;
    try {
      saved = await deposits.save({ readingId: entry.id, photo: entry.photo, reading: entry.reading, form: entry.form, result });
    } finally {
      entry.submitting = false;
    }
    readings.remove(entry.id);
    log(`deposit ${saved.id}: ${result.status}`);
    send(res, 201, { deposit_id: saved.id, ...shape(result) });
  }

  return http.createServer(async (req, res) => {
    try {
      const url = new URL(req.url, 'http://localhost');
      if ((req.method === 'GET' || req.method === 'HEAD') && FILES[url.pathname]) {
        const [file, type] = FILES[url.pathname];
        return send(res, 200, await readFile(new URL(`./public/${file}`, import.meta.url)), type);
      }
      const photo = url.pathname.match(/^\/api\/readings\/([0-9a-f-]{36})\/photo$/);
      if (req.method === 'GET' && photo) {
        const entry = readings.get(photo[1]);
        return entry ? send(res, 200, entry.photo.bytes, entry.photo.type) : send(res, 404, unknownReading);
      }
      if (req.method === 'POST' && url.pathname === '/api/read') return await read(req, res);
      if (req.method === 'POST' && url.pathname === '/api/validate') return await judged(req, res, false);
      if (req.method === 'POST' && url.pathname === '/api/submit') return await judged(req, res, true);
      return send(res, 404, { error: 'not found' });
    } catch (err) {
      if (!res.headersSent) send(res, err.status ?? 500, { error: err.message });
    }
  });
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const port = Number(process.env.PORT ?? 3000);
  const modelUrl = process.env.MODEL_URL ?? 'http://127.0.0.1:8080/v1';
  const accountLengths = process.env.ACCOUNT_LENGTHS ? JSON.parse(await readFile(process.env.ACCOUNT_LENGTHS, 'utf8')) : {};
  const depositsDir = process.env.DEPOSITS_DIR ? path.resolve(process.env.DEPOSITS_DIR) : undefined;
  const readingTtlMs = process.env.READING_MINUTES ? Number(process.env.READING_MINUTES) * 60_000 : undefined;
  const app = createApp(createReader({ modelUrl, model: process.env.MODEL, accountLengths }), {
    accountLengths, depositsDir, readingTtlMs, log: console.log,
  });
  app.listen(port, '127.0.0.1', () => console.log(`deposit page on http://127.0.0.1:${port} (model server: ${modelUrl})`));
}
