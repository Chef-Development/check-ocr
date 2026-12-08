// Just enough of a DOM to run public/app.js in Node (no dependency): elements with ids, text,
// children, attributes, classes and events. Setting innerHTML or outerHTML throws, so a test fails
// if the page ever parses text as HTML.
import { readFileSync } from 'node:fs';
import vm from 'node:vm';

class Element {
  constructor(doc, tag) {
    Object.assign(this, { doc, tagName: tag.toUpperCase(), children: [], attributes: {}, listeners: {}, text: '' });
    Object.assign(this, { id: '', className: '', hidden: false, value: '', checked: false, disabled: false, type: '', files: [] });
    const classes = () => new Set(this.className.split(/\s+/).filter(Boolean));
    this.classList = {
      contains: (c) => classes().has(c),
      toggle: (c, on) => {
        const s = classes();
        if (on ?? !s.has(c)) s.add(c); else s.delete(c);
        this.className = [...s].join(' ');
      },
    };
  }
  get textContent() { return this.text + this.children.map((c) => c.textContent).join(''); }
  set textContent(v) { this.text = String(v); this.children = []; }
  set innerHTML(v) { throw new Error(`innerHTML set to ${v}`); }
  set outerHTML(v) { throw new Error(`outerHTML set to ${v}`); }
  set htmlFor(v) { this.attributes.for = v; }
  append(...nodes) {
    for (const n of nodes) {
      const node = typeof n === 'string' ? Object.assign(new Element(this.doc, '#text'), { text: n }) : n;
      node.parent = this;
      this.children.push(node);
    }
  }
  replaceChildren(...nodes) { this.children = []; this.text = ''; this.append(...nodes); }
  setAttribute(k, v) { this.attributes[k] = String(v); }
  getAttribute(k) { return this.attributes[k] ?? null; }
  addEventListener(type, f) { (this.listeners[type] ??= []).push(f); }
  dispatch(type, extra = {}) {
    for (const f of this.listeners[type] ?? []) f({ target: this, preventDefault() {}, ...extra });
  }
  *walk() { for (const c of this.children) { yield c; yield* c.walk(); } }
  // Selectors used by app.js: '.class', 'tag', '#id tag', each possibly a descendant list.
  querySelectorAll(selector) {
    const [first, ...rest] = selector.trim().split(/\s+/);
    const match = (el, s) => (s.startsWith('.') ? el.classList.contains(s.slice(1)) : s.startsWith('#') ? el.id === s.slice(1) : el.tagName === s.toUpperCase());
    let found = [...this.walk()].filter((el) => match(el, first));
    for (const s of rest) found = found.flatMap((el) => [...el.walk()].filter((d) => match(d, s)));
    return found;
  }
  querySelector(selector) { return this.querySelectorAll(selector)[0] ?? null; }
}

// The page's static elements, built from public/index.html: every element with an id, nested as in
// the file (by indentation-free parsing of open and close tags).
export function loadPage(origin) {
  const html = readFileSync(new URL('../public/index.html', import.meta.url), 'utf8');
  const doc = {};
  const root = new Element(doc, 'html');
  const stack = [root];
  const VOID = new Set(['meta', 'input', 'img', 'br', 'link']);
  for (const m of html.matchAll(/<(\/?)([a-z0-9]+)([^>]*)>/gi)) {
    const [, close, tag, attrs] = m;
    if (['html', 'meta', 'title', 'style', 'script'].includes(tag.toLowerCase())) continue;
    if (close) {
      if (stack.length > 1) stack.pop();
      continue;
    }
    const el = new Element(doc, tag);
    for (const [, k, v] of attrs.matchAll(/([a-z-]+)(?:="([^"]*)")?/gi)) {
      if (k === 'id') el.id = v;
      else if (k === 'class') el.className = v;
      else if (k === 'hidden') el.hidden = true;
      else if (k === 'type') el.type = v;
      else if (k === 'disabled') el.disabled = true;
      else el.attributes[k] = v ?? '';
    }
    stack.at(-1).append(el);
    if (!VOID.has(tag.toLowerCase()) && !attrs.trim().endsWith('/')) stack.push(el);
  }
  Object.assign(doc, {
    getElementById: (id) => [...root.walk()].find((el) => el.id === id) ?? null,
    createElement: (tag) => new Element(doc, tag),
    createElementNS: (ns, tag) => new Element(doc, tag),
    querySelector: (s) => root.querySelector(s),
    querySelectorAll: (s) => root.querySelectorAll(s),
  });
  const window = { location: { reloaded: 0, reload() { this.reloaded += 1; } } };
  const context = vm.createContext({
    document: doc, window, URL, Blob, JSON, Promise, Set, Map, Object, String, Number, Array, encodeURIComponent,
    setTimeout, clearTimeout, performance,
    fetch: (url, init) => fetch(new URL(url, origin), init),
  });
  vm.runInContext(readFileSync(new URL('../public/app.js', import.meta.url), 'utf8'), context);
  return { doc, window, root, $: doc.getElementById };
}
