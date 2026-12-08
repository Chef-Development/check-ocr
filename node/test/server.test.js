import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import { createReader } from '../pipeline.js';
import { createApp } from '../server.js';
import { fakeModel, answers, photo, listen, GOOD } from './fake-model.js';

async function setup(t, reply = answers(), timeoutMs) {
  const { url: modelUrl, requests } = await fakeModel(t, reply);
  const app = createApp(createReader({ modelUrl, timeoutMs }));
  const url = await listen(app);
  t.after(() => { app.closeAllConnections(); app.close(); });
  return { url, requests };
}

test('reads a photo sent as the body', async (t) => {
  const { url } = await setup(t);
  const res = await fetch(`${url}/api/read`, { method: 'POST', headers: { 'content-type': 'image/jpeg' }, body: await photo() });
  const body = await res.json();
  assert.equal(res.status, 200);
  assert.equal(body.decision, 'pass');
  assert.deepEqual(body.fields, GOOD);
  assert.match(body.crops.micr_crop.image, /^data:image\/png;base64,/);
  assert.ok(body.seconds >= 0);
  assert.equal((await fetch(url)).headers.get('content-type'), 'text/html; charset=utf-8');
});

test('reads a photo sent as a data URL in JSON', async (t) => {
  const { url, requests } = await setup(t);
  const image = `data:image/jpeg;base64,${(await photo()).toString('base64')}`;
  const res = await fetch(`${url}/api/read`, { method: 'POST', body: JSON.stringify({ image }) });
  assert.equal(res.status, 200);
  assert.equal(requests[0].image, image);
});

test('rejects requests that are not an image', async (t) => {
  const { url, requests } = await setup(t);
  const post = (body, type) => fetch(`${url}/api/read`, { method: 'POST', headers: type ? { 'content-type': type } : {}, body });
  assert.equal((await post(JSON.stringify({ image: 'hello' }))).status, 400);
  assert.equal((await post('not json')).status, 400);
  assert.equal((await post('GIF89a....', 'image/gif')).status, 400);
  assert.equal((await post(Buffer.alloc(21 * 1024 * 1024), 'image/jpeg')).status, 413);
  assert.equal((await fetch(`${url}/nope`)).status, 404);
  assert.equal(requests.length, 0);
});

test('a failing model server is a 502', async (t) => {
  const model = http.createServer((req, res) => {
    if (req.url === '/v1/models') return res.end(JSON.stringify({ data: [{ id: 'stub-model' }] }));
    res.writeHead(500);
    res.end('{"error": {"message": "boom"}}');
  });
  const modelUrl = `${await listen(model)}/v1`;
  const app = createApp(createReader({ modelUrl }));
  const url = await listen(app);
  t.after(() => { model.close(); app.close(); });
  const res = await fetch(`${url}/api/read`, { method: 'POST', headers: { 'content-type': 'image/jpeg' }, body: await photo() });
  assert.equal(res.status, 502);
  assert.match((await res.json()).error, /answered 500/);
});

test('a hung model server times out', async (t) => {
  const { url } = await setup(t, () => new Promise(() => {}), 200);
  const res = await fetch(`${url}/api/read`, { method: 'POST', headers: { 'content-type': 'image/jpeg' }, body: await photo() });
  assert.equal(res.status, 502);
  assert.match((await res.json()).error, /timed out/);
});
