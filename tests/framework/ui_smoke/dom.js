// Minimal DOM stand-in so the flow builder (app.js) can be smoke-tested in Node without a browser.
class Node_ { constructor() { this.childNodes = []; this.parentNode = null; }
  append(...cs) { for (const c of cs) { if (typeof c !== 'string' && !(c instanceof Node_)) throw new Error('append got non-node: ' + Object.prototype.toString.call(c)); const n = typeof c === 'string' ? new Text_(c) : c; if (n.parentNode) n.parentNode._rm(n); n.parentNode = this; this.childNodes.push(n); } }
  appendChild(c) { this.append(c); return c; }
  _rm(n) { this.childNodes = this.childNodes.filter((x) => x !== n); n.parentNode = null; }
  replaceWith(n) { const p = this.parentNode; const i = p.childNodes.indexOf(this); if (n.parentNode) n.parentNode._rm(n); p.childNodes[i] = n; n.parentNode = p; this.parentNode = null; }
  remove() { if (this.parentNode) this.parentNode._rm(this); }
  replaceChildren(...cs) { for (const c of this.childNodes) c.parentNode = null; this.childNodes = []; this.append(...cs); }
  get textContent() { return this.childNodes.map((c) => c.textContent).join(''); }
  set textContent(v) { this.replaceChildren(); if (v !== '' && v != null) this.append(new Text_(String(v))); }
}
class Text_ extends Node_ { constructor(t) { super(); this.data = t; } get textContent() { return this.data; } set textContent(v) { this.data = v; } }
class Element_ extends Node_ {
  constructor(tag) { super(); this.tagName = tag.toUpperCase(); this.attributes = {}; this.listeners = {}; this.dataset = {}; this._value = ''; this.checked = false; this.disabled = false;
    const self = this; this.classList = { _s: () => new Set((self.attributes.class || '').split(/\s+/).filter(Boolean)),
      contains: (c) => self.classList._s().has(c), add: (c) => { const s = self.classList._s(); s.add(c); self.attributes.class = [...s].join(' '); },
      remove: (c) => { const s = self.classList._s(); s.delete(c); self.attributes.class = [...s].join(' '); },
      toggle: (c, f) => { const on = f === undefined ? !self.classList.contains(c) : f; on ? self.classList.add(c) : self.classList.remove(c); return on; } }; }
  get className() { return this.attributes.class || ''; } set className(v) { this.attributes.class = v; }
  get id() { return this.attributes.id || ''; } set id(v) { this.attributes.id = v; }
  get value() { if (this.tagName === 'SELECT' && !this._value) { const o = this.querySelector('option'); return o ? o.value : ''; } return this._value; }
  set value(v) { this._value = String(v); }
  get options() { return this.querySelectorAll('option'); }
  setAttribute(k, v) { v = String(v); if (k.startsWith('data-')) this.dataset[k.slice(5).replace(/-(.)/g, (_, c) => c.toUpperCase())] = v; if (k === 'value') this._value = v; this.attributes[k] = v; }
  getAttribute(k) { if (k.startsWith('data-')) return this.dataset[k.slice(5)] ?? null; return this.attributes[k] ?? null; }
  addEventListener(t, f) { (this.listeners[t] ||= []).push(f); }
  dispatch(t, extra = {}) { const ev = { type: t, target: this, currentTarget: this, preventDefault() {}, stopPropagation() {}, ...extra }; for (const f of this.listeners[t] || []) f(ev); }
  click() { if (!this.disabled) this.dispatch('click'); }
  focus() { document.activeElement = this; } blur() {}
  closest(sel) { let n = this; while (n && n instanceof Element_) { if (matches(n, sel)) return n; n = n.parentNode; } return null; }
  matches(sel) { return matches(this, sel); }
  *_walk() { for (const c of this.childNodes) if (c instanceof Element_) { yield c; yield* c._walk(); } }
  querySelectorAll(sel) { return [...this._walk()].filter((e) => sel.split(',').some((s) => matchesChain(e, s.trim(), this))); }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
}
function matchCompound(e, c) {
  const re = /(^[a-zA-Z][\w-]*)|#([\w-]+)|\.([\w-]+)|\[([\w-]+)(?:="([^"]*)")?\]/g; let m;
  while ((m = re.exec(c))) {
    if (m[1] && e.tagName !== m[1].toUpperCase()) return false;
    if (m[2] && e.id !== m[2]) return false;
    if (m[3] && !e.classList.contains(m[3])) return false;
    if (m[4]) { const v = e.getAttribute(m[4]); if (v === null || (m[5] !== undefined && v !== m[5])) return false; }
  }
  return true;
}
function matches(e, sel) { return sel.split(',').some((s) => matchesChain(e, s.trim(), null)); }
function matchesChain(e, sel, root) {
  const parts = sel.split(/\s+/); if (!matchCompound(e, parts[parts.length - 1])) return false;
  let i = parts.length - 2, n = e.parentNode;
  while (i >= 0 && n && n !== root?.parentNode) { if (n instanceof Element_ && matchCompound(n, parts[i])) i--; n = n.parentNode; }
  return i < 0;
}
const document = new Element_('document');
document.createElement = (t) => new Element_(t);
document.createElementNS = (_, t) => new Element_(t);
document.createTextNode = (t) => new Text_(t);
document.activeElement = null;
module.exports = { document, Element_, Node_, Text_ };
