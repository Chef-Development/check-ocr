import { review } from './rules.js';

const TEXT_FIELDS = [
  'routing_number', 'account_number', 'check_number', 'amount_numeric', 'amount_written',
  'date', 'payee', 'payer_name', 'payer_address', 'bank_name', 'memo',
];
const nullableText = { anyOf: [{ type: 'string' }, { type: 'null' }] };
export const SCHEMA = {
  type: 'object',
  additionalProperties: false,
  properties: {
    ...Object.fromEntries(TEXT_FIELDS.map((name) => [name, nullableText])),
    signature_present: { type: 'boolean' },
  },
  required: [...TEXT_FIELDS, 'signature_present'],
};
export const PROMPT =
  'Read this check and return its fields as JSON. Copy text exactly as it appears. ' +
  'Use null for any field that is absent or unreadable; never guess. ' +
  'routing_number, account_number and check_number are digits only, read from the line of numbers along the bottom edge. ' +
  'amount_numeric is the amount in figures. amount_written is the amount in words.';

// The demo server and the evaluation tool both read checks through this one function.
export function createReader({ modelUrl, model, timeoutMs = 120_000 }) {
  const call = (path, init) => fetch(`${modelUrl}${path}`, { ...init, signal: AbortSignal.timeout(timeoutMs) });

  async function extract(image) {
    model ??= (await (await call('/models')).json()).data[0].id;
    const res = await call('/chat/completions', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({
        model,
        temperature: 0,
        max_tokens: 500,
        response_format: { type: 'json_schema', json_schema: { name: 'check', strict: true, schema: SCHEMA } },
        messages: [{
          role: 'user',
          content: [{ type: 'image_url', image_url: { url: image } }, { type: 'text', text: PROMPT }],
        }],
      }),
    });
    if (!res.ok) throw new Error(`model server answered ${res.status}`);
    const fields = JSON.parse((await res.json()).choices[0].message.content);
    for (const name of TEXT_FIELDS) {
      if (typeof fields[name] !== 'string' && fields[name] !== null) throw new Error(`model output has a bad ${name}`);
    }
    if (typeof fields.signature_present !== 'boolean') throw new Error('model output has a bad signature_present');
    return fields;
  }

  return async function readCheck(image) {
    const fields = await extract(image);
    return { fields, ...review(fields) };
  };
}
