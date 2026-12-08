// The deposit page (brief 11). Every rule runs on the server: this script only shows what the server
// says. Text read from a check, and every message, is inserted with textContent, never as HTML.
const FIELDS = [
  { name: 'routing_number', label: 'Routing number', hint: 'Nine digits, at the bottom left of the check.', mode: 'numeric', mono: true },
  { name: 'account_number', label: 'Account number', hint: 'At the bottom of the check, after the routing number.', mode: 'numeric', mono: true },
  { name: 'check_number', label: 'Check number', hint: 'Usually at the top right. Leave it empty if there is none.', mode: 'numeric', mono: true },
  { name: 'amount', label: 'Amount in dollars', hint: 'Dollars and cents, like 125.00.', mode: 'decimal', mono: true },
  { name: 'date', label: 'Date on the check', type: 'date' },
  { name: 'payee', label: 'Pay to the order of', hint: 'The name on the “Pay to the order of” line.' },
  { name: 'memo', label: 'Memo', hint: 'Leave it empty if there is none.' },
];
const SHOWN = { payer_name: 'From', payer_address: 'Address', bank_name: 'Bank' };
const CROPS = {
  micr_crop: ['The line of numbers at the bottom', ['routing_number', 'account_number', 'check_number']],
  amount_numeric_crop: ['The amount in numbers', ['amount_numeric']],
  amount_written_crop: ['The amount in words', ['amount_written']],
};
const CROP_NAMES = {
  routing_number: 'routing number', account_number: 'account number', check_number: 'check number',
  amount_numeric: 'amount', amount_written: 'amount',
};

const $ = (id) => document.getElementById(id);
const el = (tag, text, className) => {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (className) node.className = className;
  return node;
};

let readingId = null;
const confirmed = new Set();
let seq = 0;        // the latest validation asked for
let shownSeq = 0;   // the validation shown
let timer = null;

const valueOf = (name) => $(`in-${name}`).value;
const values = () => Object.fromEntries(FIELDS.map((f) => [f.name, valueOf(f.name)]));
const body = () => JSON.stringify({ reading_id: readingId, values: values(), confirmations: [...confirmed] });

async function post(url, payload, type = 'application/json') {
  const res = await fetch(url, { method: 'POST', headers: { 'content-type': type }, body: payload });
  let out = null;
  try { out = await res.json(); } catch { /* not JSON */ }
  return { status: res.status, out: out ?? { error: `The server answered ${res.status}.` } };
}

// ------------------------------------------------------------------ reading the photo

async function read(file) {
  if (!file) return;
  for (const b of document.querySelectorAll('#pick input')) b.disabled = true;
  $('deposit').hidden = true;
  $('done').hidden = true;
  $('status').className = 'muted';
  $('status').textContent = 'Reading your check… this takes about ten seconds.';
  try {
    const type = file.type === 'image/jpeg' || file.type === 'image/png' ? file.type : 'application/octet-stream';
    if (type === 'application/octet-stream') throw new Error('Please choose a JPEG or PNG photo.');
    const { status, out } = await post('/api/read', file, type);
    if (status !== 200) throw new Error(out.error ?? 'We could not read this photo.');
    show(out);
    $('status').textContent = 'Check every field against your check, then submit.';
  } catch (err) {
    $('status').className = 'bad';
    $('status').textContent = err.message.startsWith('the photo') || err.message.startsWith('the model')
      ? 'We could not read this photo. Please try another one.' : err.message;
  } finally {
    for (const b of document.querySelectorAll('#pick input')) { b.disabled = false; b.value = ''; }
  }
}

function show({ reading_id: id, form, check, reading }) {
  readingId = id;
  confirmed.clear();

  $('fields').replaceChildren(...FIELDS.map((f) => {
    const box = el('div', null, 'field');
    box.id = `f-${f.name}`;
    const input = el('input', null, f.mono ? 'mono' : '');
    Object.assign(input, { id: `in-${f.name}`, name: f.name, type: f.type ?? 'text', value: form.values[f.name] ?? '', autocomplete: 'off' });
    if (f.mode) input.inputMode = f.mode;
    input.setAttribute('aria-describedby', `why-${f.name} err-${f.name}`);
    input.addEventListener('input', () => edited(f.name));
    const label = el('label', f.label);
    label.htmlFor = input.id;
    box.append(label);
    if (f.hint) box.append(el('div', f.hint, 'hint'));
    box.append(input);
    const why = el('div', form.empty[f.name]?.text ?? null, 'why');
    why.id = `why-${f.name}`;
    why.hidden = !form.empty[f.name];
    const err = el('div', null, 'error');
    err.id = `err-${f.name}`;
    box.append(why, err, el('div', null, 'flags'));
    return box;
  }));

  $('shown').replaceChildren(...Object.entries(SHOWN).flatMap(([k, label]) => [el('dt', label), el('dd', form.shown[k] ?? 'Not read')]));

  const img = document.querySelector('#photo img');
  img.src = `/api/readings/${encodeURIComponent(id)}/photo`;
  const svg = document.querySelector('#photo svg');
  svg.setAttribute('viewBox', `0 0 ${reading.image_size[0]} ${reading.image_size[1]}`);
  svg.replaceChildren(...Object.values(reading.boxes_on_photo).filter(Boolean).map(([x0, y0, x1, y1]) => {
    const rect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
    for (const [k, v] of Object.entries({ x: x0, y: y0, width: x1 - x0, height: y1 - y0 })) rect.setAttribute(k, String(v));
    return rect;
  }));
  $('photo-note').textContent = [
    reading.orientation?.applied ? 'Your photo was turned the way your phone saw it.' : null,
    reading.turned ? 'Your photo was upside down, so we turned it.' : null,
    'The boxes show where we found the line of numbers and the two amounts.',
  ].filter(Boolean).join(' ');

  $('crops').replaceChildren(...Object.entries(CROPS).map(([task, [title, names]]) => {
    const c = reading.crops[task];
    const box = el('div', null, 'crop');
    box.append(el('div', title));
    if (!c?.image) {
      box.append(el('div', 'We could not find this part of the check.', 'said'));
      return box;
    }
    const pic = el('img');
    pic.alt = title;
    pic.src = c.image.startsWith('data:image/png;base64,') ? c.image : '';
    let said;
    try {
      const parsed = JSON.parse(c.reply);
      said = names.map((n) => `${CROP_NAMES[n]}: ${typeof parsed[n] === 'string' ? parsed[n] : 'not read'}`).join(', ');
    } catch {
      said = 'not readable';
    }
    box.append(pic, el('div', `We read ${said}.`, 'said'));
    return box;
  }));

  $('deposit').hidden = false;
  apply(check);
  validate();
}

// ------------------------------------------------------------------ errors and flags, as the server says

function flagBox(flag) {
  const box = el('div', null, 'flag');
  box.append(el('div', flag.text));
  const label = el('label');
  const tick = el('input');
  tick.type = 'checkbox';
  tick.checked = confirmed.has(flag.code);
  tick.addEventListener('change', () => {
    if (tick.checked) confirmed.add(flag.code);
    else confirmed.delete(flag.code);
    validate(0);
  });
  label.append(tick, el('span', 'I have checked this against my check, and it is right.'));
  box.append(label);
  return box;
}

function apply(result) {
  const errors = result.errors.filter((e) => e.code !== 'flag_not_confirmed');
  for (const f of FIELDS) {
    const mine = errors.filter((e) => e.field === f.name);
    const flags = result.flags.filter((x) => x.field === f.name);
    const box = $(`f-${f.name}`);
    $(`err-${f.name}`).textContent = mine.map((e) => e.text).join(' ');
    box.classList.toggle('has-error', mine.length > 0);
    box.classList.toggle('has-flag', flags.length > 0);
    box.querySelector('.flags').replaceChildren(...flags.map(flagBox));
    $(`in-${f.name}`).setAttribute('aria-invalid', String(mine.length > 0));
  }
  const general = result.flags.filter((x) => !FIELDS.some((f) => f.name === x.field));
  $('general').replaceChildren(...(general.length ? [el('h3', 'Please confirm'), ...general.map(flagBox)] : []));

  const open = result.flags.filter((x) => !x.confirmed).length;
  const parts = [];
  const fields = new Set(errors.map((e) => e.field)).size;
  if (fields) parts.push(`correct ${fields === 1 ? 'the field' : `${fields} fields`} marked in red`);
  if (open) parts.push(`confirm ${open === 1 ? 'the item' : `${open} items`} marked in amber`);
  $('todo').textContent = parts.length
    ? `To submit, ${parts.join(' and ')}.`
    : result.flags.length
      ? 'Ready to submit. Because of the items in amber, our staff will check this deposit before it is complete.'
      : 'Ready to submit.';
  $('submit').disabled = result.status === 'refused';
}

function edited(name) {
  // A change to the value makes the customer's earlier confirmation of that value's flag void.
  for (const code of [...confirmed]) if (code === `${name}_changed`) confirmed.delete(code);
  validate();
}

function validate(delay = 250) {
  const mine = ++seq;
  $('submit').disabled = true;
  clearTimeout(timer);
  timer = setTimeout(async () => {
    const { status, out } = await post('/api/validate', body()).catch(() => ({ status: 0, out: {} }));
    if (mine !== seq || mine < shownSeq) return;
    shownSeq = mine;
    if (status === 200) apply(out);
    else if (status === 404) expired(out);
    else $('todo').textContent = 'We could not check the form just now. Please try again.';
  }, delay);
}

function expired(out) {
  $('deposit').hidden = true;
  $('status').className = 'bad';
  $('status').textContent = out.error ?? 'This photo’s reading has expired. Please upload the photo again.';
}

// ------------------------------------------------------------------ submitting

async function submit(event) {
  event.preventDefault();
  clearTimeout(timer);
  const mine = ++seq;
  $('submit').disabled = true;
  const { status, out } = await post('/api/submit', body()).catch(() => ({ status: 0, out: {} }));
  shownSeq = mine;
  if (status === 201) return done(out);
  if (status === 422) return apply(out);
  if (status === 404) return expired(out);
  $('todo').textContent = out.error ?? 'We could not submit the deposit just now. Please try again.';
  $('submit').disabled = false;
}

function done(out) {
  $('deposit').hidden = true;
  $('start').hidden = true;
  const box = $('done');
  box.className = `card ${out.status}`;
  const again = el('button', 'Deposit another check', 'button secondary');
  again.type = 'button';
  again.addEventListener('click', () => window.location.reload());
  if (out.status === 'accepted') {
    box.replaceChildren(el('strong', 'Deposit accepted'), el('p', `Your reference is ${out.deposit_id}.`), again);
  } else {
    const list = el('ul');
    list.append(...out.flags.map((f) => el('li', f.text)));
    box.replaceChildren(
      el('strong', 'Deposit received: our staff will check it'),
      el('p', 'We will check these before the deposit is complete:'),
      list,
      el('p', `Your reference is ${out.deposit_id}.`),
      again,
    );
  }
  box.hidden = false;
}

$('camera').addEventListener('change', (e) => read(e.target.files[0]));
$('file').addEventListener('change', (e) => read(e.target.files[0]));
$('form').addEventListener('submit', submit);
