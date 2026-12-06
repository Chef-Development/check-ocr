import http from 'node:http';
import { readFile } from 'node:fs/promises';
import { pathToFileURL } from 'node:url';
import { createReader } from './pipeline.js';

const MAX_BODY = 12 * 1024 * 1024;
const PAGE = new URL('./public/index.html', import.meta.url);

async function readJson(req) {
  const chunks = [];
  let size = 0;
  for await (const chunk of req) {
    size += chunk.length;
    if (size > MAX_BODY) throw Object.assign(new Error('image too large'), { status: 413 });
    chunks.push(chunk);
  }
  return JSON.parse(Buffer.concat(chunks).toString());
}

function send(res, status, body, type = 'application/json') {
  res.writeHead(status, { 'content-type': type });
  res.end(type === 'application/json' ? JSON.stringify(body) : body);
}

export function createApp(readCheck) {
  return http.createServer(async (req, res) => {
    try {
      if (req.method === 'GET' && req.url === '/') return send(res, 200, await readFile(PAGE), 'text/html; charset=utf-8');
      if (req.method !== 'POST' || req.url !== '/api/extract') return send(res, 404, { error: 'not found' });

      const { image } = await readJson(req);
      if (typeof image !== 'string' || !image.startsWith('data:image/')) return send(res, 400, { error: 'expected an image' });
      const started = performance.now();
      let result;
      try {
        result = await readCheck(image);
      } catch (err) {
        const reason = err.name === 'TimeoutError' ? 'timed out' : err.cause?.code ?? err.message;
        return send(res, 502, { error: `the model server failed: ${reason}` });
      }
      send(res, 200, { ...result, seconds: (performance.now() - started) / 1000 });
    } catch (err) {
      send(res, err.status ?? 400, { error: err.message });
    }
  });
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const port = Number(process.env.PORT ?? 3000);
  const modelUrl = process.env.MODEL_URL ?? 'http://127.0.0.1:8080/v1';
  createApp(createReader({ modelUrl, model: process.env.MODEL })).listen(port, '127.0.0.1', () =>
    console.log(`check demo on http://localhost:${port} (model server: ${modelUrl})`),
  );
}
