import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import { once } from 'node:events';
import { createReader, SCHEMA } from '../pipeline.js';
import { createApp } from '../server.js';

const fields = {
  routing_number: '011000015', account_number: '000123456789', check_number: '1042',
  amount_numeric: '$125.00', amount_written: 'One hundred twenty-five and 00/100', date: '12/06/2026',
  payee: 'Acme Hardware', payer_name: null, payer_address: null, bank_name: null, memo: null,
  signature_present: true,
};
const IMAGE = 'data:image/jpeg;base64,/9j/4AAQ';

async function listen(server) {
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  return `http://127.0.0.1:${server.address().port}`;
}

// Stands in for the model server; `reply` decides what each chat completion returns.
async function setup(t, reply, timeoutMs) {
  const requests = [];
  const model = http.createServer(async (req, res) => {
    if (req.url === '/v1/models') return res.end(JSON.stringify({ data: [{ id: 'stub-model' }] }));
    let body = '';
    for await (const chunk of req) body += chunk;
    requests.push(JSON.parse(body));
    const content = await reply();
    res.end(JSON.stringify({ choices: [{ message: { content } }] }));
  });
  const modelUrl = `${await listen(model)}/v1`;
  const app = createApp(createReader({ modelUrl, timeoutMs }));
  const url = await listen(app);
  t.after(() => { model.closeAllConnections(); model.close(); app.close(); });
  const post = (body) => fetch(`${url}/api/extract`, { method: 'POST', body: JSON.stringify(body) });
  return { url, post, requests };
}

test('reads a check end to end', async (t) => {
  const { url, post, requests } = await setup(t, () => JSON.stringify(fields));
  const res = await post({ image: IMAGE });
  const body = await res.json();
  assert.equal(res.status, 200);
  assert.equal(body.decision, 'pass');
  assert.equal(body.amount_cents, 12500);
  assert.equal(requests[0].model, 'stub-model');
  assert.equal(requests[0].temperature, 0);
  assert.deepEqual(requests[0].response_format.json_schema.schema, SCHEMA);
  assert.equal(requests[0].messages[0].content[0].image_url.url, IMAGE);
  assert.equal((await fetch(url)).headers.get('content-type'), 'text/html; charset=utf-8');
});

test('bad model output is an error, never a result', async (t) => {
  const replies = ['not json', JSON.stringify({ ...fields, payee: 42 }), JSON.stringify({ ...fields, memo: undefined })];
  const { post } = await setup(t, () => replies.shift());
  for (let i = 0; i < 3; i++) assert.equal((await post({ image: IMAGE })).status, 502);
});

test('a hung model server times out', async (t) => {
  const { post } = await setup(t, () => new Promise(() => {}), 200);
  const res = await post({ image: IMAGE });
  assert.equal(res.status, 502);
  assert.match((await res.json()).error, /timed out/);
});

test('rejects requests that are not an image', async (t) => {
  const { url, post } = await setup(t, () => JSON.stringify(fields));
  assert.equal((await post({ image: 'hello' })).status, 400);
  assert.equal((await post({ image: IMAGE + 'A'.repeat(13 * 1024 * 1024) })).status, 413);
  assert.equal((await fetch(`${url}/nope`)).status, 404);
});
