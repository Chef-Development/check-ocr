// A fake OpenAI-compatible model server for the tests: answers each request by its task.
import http from 'node:http';
import { once } from 'node:events';
import sharp from 'sharp';
import { PROMPTS } from '../pipeline.js';

export const GOOD = {
  routing_number: '011000015', account_number: '12345678', check_number: '1001',
  amount_numeric: '125.00', amount_written: 'One hundred twenty-five and 00/100', date: '12/01/2026',
  payee: 'Ann Lee', payer_name: 'Bo Diaz', payer_address: null, bank_name: 'First Bank', memo: null,
  signature_present: true,
};
// Upright boxes, in thousandths: the MICR line below the amounts, figures right of the words.
export const UPRIGHT = { micr_line: [100, 850, 900, 900], amount_numeric: [750, 400, 900, 460], amount_written: [100, 480, 700, 540] };
export const UPSIDE_DOWN = { micr_line: [100, 100, 900, 150], amount_numeric: [100, 540, 250, 600], amount_written: [300, 460, 900, 520] };

const taskOf = (text) => Object.keys(PROMPTS).find((k) => PROMPTS[k] === text);

export async function listen(server) {
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  return `http://127.0.0.1:${server.address().port}`;
}

// reply(task, request, nth call of that task) -> the reply text, or a promise of it.
export async function fakeModel(t, reply) {
  const requests = [];
  const seen = {};
  const server = http.createServer(async (req, res) => {
    if (req.url === '/v1/models') return res.end(JSON.stringify({ data: [{ id: 'stub-model' }] }));
    let body = '';
    for await (const chunk of req) body += chunk;
    const request = JSON.parse(body);
    const [image, prompt] = request.messages[0].content;
    const task = taskOf(prompt.text);
    seen[task] = (seen[task] ?? 0) + 1;
    requests.push({ task, image: image.image_url.url, request });
    const content = await reply(task, request, seen[task]);
    res.end(JSON.stringify({ choices: [{ message: { role: 'assistant', content }, finish_reason: 'stop' }] }));
  });
  const url = `${await listen(server)}/v1`;
  t.after(() => { server.closeAllConnections(); server.close(); });
  return { url, requests };
}

// A plain answer for every task, with any of them replaced.
export function answers(overrides = {}) {
  const base = {
    full: JSON.stringify(GOOD),
    locate: JSON.stringify(UPRIGHT),
    micr_crop: JSON.stringify({ routing_number: GOOD.routing_number, account_number: GOOD.account_number, check_number: GOOD.check_number }),
    amount_numeric_crop: JSON.stringify({ amount_numeric: GOOD.amount_numeric }),
    amount_written_crop: JSON.stringify({ amount_written: GOOD.amount_written }),
  };
  return (task, request, nth) => {
    const v = overrides[task] ?? base[task];
    return typeof v === 'function' ? v(nth, request) : v;
  };
}

// A 600 x 300 test photo, white with a red block in the top-left corner, as JPEG.
export async function photo() {
  const red = await sharp({ create: { width: 60, height: 30, channels: 3, background: '#ff0000' } }).png().toBuffer();
  return sharp({ create: { width: 600, height: 300, channels: 3, background: '#ffffff' } })
    .composite([{ input: red, left: 0, top: 0 }]).jpeg({ quality: 95 }).toBuffer();
}

// The colour of one pixel of an image sent as a data URL.
export async function pixel(url, x, y) {
  const bytes = Buffer.from(url.split(',')[1], 'base64');
  const { data, info } = await sharp(bytes).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  const i = (y * info.width + x) * 3;
  return { rgb: [data[i], data[i + 1], data[i + 2]], width: info.width, height: info.height };
}
