/* Shared helpers. Plain JavaScript, no build step, no external requests.
 * Text from the server (model output, names) is always inserted as text, never as HTML. */
"use strict";

const DF = (window.DF = window.DF || {});

DF.state = {
  meta: null,
  primitives: {},
  personaNames: {},
  models: {},
};

// ── DOM ──────────────────────────────────────────────────────────────────────
function el(tag, attrs, ...children) {
  const node = document.createElement(tag);
  applyAttrs(node, attrs || {});
  appendAll(node, children);
  return node;
}

const SVG_NS = "http://www.w3.org/2000/svg";
function svg(tag, attrs, ...children) {
  const node = document.createElementNS(SVG_NS, tag);
  applyAttrs(node, attrs || {}, true);
  appendAll(node, children);
  return node;
}

function applyAttrs(node, attrs, isSvg) {
  for (const [key, value] of Object.entries(attrs)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") {
      if (isSvg) node.setAttribute("class", value);
      else node.className = value;
    } else if (key === "text") node.textContent = value;
    else if (key === "style" && typeof value === "object") {
      for (const [prop, v] of Object.entries(value)) {
        if (v === undefined || v === null) continue;
        if (prop.startsWith("--")) node.style.setProperty(prop, v);
        else node.style[prop] = v;
      }
    } else if (key.startsWith("on") && typeof value === "function") {
      node.addEventListener(key.slice(2).toLowerCase(), value);
    } else if (key === "value" && !isSvg) node.value = value;
    else if (key === "checked" && !isSvg) node.checked = Boolean(value);
    else if (key === "dataset") Object.assign(node.dataset, value);
    else node.setAttribute(key, value === true ? "" : String(value));
  }
}

function appendAll(node, children) {
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
}

function clear(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
  return node;
}

DF.el = el;
DF.svg = svg;
DF.clear = clear;
DF.$ = (sel, root) => (root || document).querySelector(sel);

// ── server ───────────────────────────────────────────────────────────────────
DF.api = async function api(path, body) {
  const options =
    body === undefined
      ? {}
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        };
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok && !data.errors) throw new Error(data.error || response.statusText);
  return data;
};

DF.loadMeta = async function loadMeta() {
  const meta = await DF.api("/api/meta");
  DF.state.meta = meta;
  DF.state.primitives = {};
  for (const p of meta.primitives) DF.state.primitives[p.name] = p;
  DF.state.personaNames = {};
  for (const p of meta.personas) DF.state.personaNames[p.key] = p.name;
  DF.state.models = {};
  for (const m of meta.models) DF.state.models[m.alias] = m;
  return meta;
};

// ── formatting ───────────────────────────────────────────────────────────────
DF.money = function money(value, digits) {
  if (value === null || value === undefined) return "?";
  if (value === 0) return "$0";
  if (value < 0.01) return "<$0.01";
  return "$" + value.toFixed(digits === undefined ? 2 : digits);
};

DF.costRange = function costRange(est) {
  if (!est) return "";
  if (est.rough_cost_usd === null || est.rough_cost_usd === undefined) return "cost unknown";
  const lo = est.min_cost_usd ?? est.rough_cost_usd;
  const hi = est.rough_cost_usd;
  return lo === hi ? "≈" + DF.money(hi) : DF.money(lo) + "–" + DF.money(hi);
};

DF.callRange = function callRange(est) {
  if (!est) return "";
  const lo = est.min_calls ?? est.max_calls;
  return lo === est.max_calls ? `${lo} calls` : `${lo}–${est.max_calls} calls`;
};

DF.pct = (v) => (v === null || v === undefined ? "–" : Math.round(v * 100) + "%");

DF.duration = function duration(ms) {
  if (ms === null || ms === undefined) return "–";
  if (ms < 1000) return Math.round(ms) + " ms";
  if (ms < 60000) return (ms / 1000).toFixed(ms < 10000 ? 1 : 0) + " s";
  const m = Math.floor(ms / 60000);
  return `${m} min ${Math.round((ms % 60000) / 1000)} s`;
};

DF.when = function when(iso) {
  if (!iso) return "";
  const d = new Date(iso);
  if (isNaN(d)) return "";
  const diff = (Date.now() - d.getTime()) / 1000;
  if (diff < 60) return "just now";
  if (diff < 3600) return Math.floor(diff / 60) + " min ago";
  if (diff < 86400) return Math.floor(diff / 3600) + " h ago";
  if (diff < 86400 * 7) return Math.floor(diff / 86400) + " d ago";
  return d.toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" });
};

DF.dateTime = function dateTime(iso) {
  const d = new Date(iso);
  if (isNaN(d)) return "";
  return d.toLocaleString(undefined, {
    month: "short", day: "numeric", hour: "numeric", minute: "2-digit",
  });
};

DF.titleCase = (s) => (s || "").replace(/[_-]+/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());

DF.personaName = (key) => (key ? DF.state.personaNames[key] || DF.titleCase(key) : "");

DF.modelLabel = function modelLabel(alias) {
  const m = DF.state.models[alias];
  if (!m) return alias;
  if (m.provider === "fake") return "Offline fake";
  const band = DF.priceBand(m);
  return `${DF.titleCase(alias)} · ${band}`;
};

DF.priceBand = function priceBand(m) {
  if (!m || m.output_per_mtok === null || m.output_per_mtok === undefined) return "";
  if (m.output_per_mtok >= 20) return "$$$";
  if (m.output_per_mtok >= 8) return "$$";
  return "$";
};

DF.modelReady = (alias) => {
  const m = DF.state.models[alias];
  return Boolean(m && m.available);
};

// ── agent colours: stable per agent within a flow ─────────────────────────────
DF.HUES = [216, 12, 152, 280, 38, 330, 190, 96, 250, 0];
DF.agentColors = function agentColors(names) {
  const map = {};
  names.forEach((name, i) => {
    map[name] = DF.HUES[i % DF.HUES.length];
  });
  return map;
};
DF.hueStyle = (hue) => ({ "--hue": String(hue === undefined ? 220 : hue) });

DF.avatar = function avatar(name, hue, size) {
  const initials = (name || "?")
    .split(/[\s_-]+/)
    .filter(Boolean)
    .slice(0, 2)
    .map((p) => p[0].toUpperCase())
    .join("");
  return el("span", {
    class: "avatar" + (size ? " avatar-" + size : ""),
    style: DF.hueStyle(hue),
    "aria-hidden": "true",
    text: initials || "?",
  });
};

// ── markdown-lite: paragraphs, bullets, numbered lists, headings, bold, code ──
const STRUCTURED = /^[\s>*_#-]*(RECOMMENDATION|CONFIDENCE|SCORE|VOTE|EIGENQUESTION|AXIS_X|AXIS_Y|QUADRANTS|CURRENT|TARGET|RESOLUTION|CASCADE|SCOPE|GATES)[\s*_]*:/i;

DF.stripStructured = (text) =>
  (text || "")
    .split("\n")
    .filter((line) => !STRUCTURED.test(line))
    .join("\n")
    .trim();

const RANKING_LINE = /^[\s>*_#-]*(FINAL\s+)?RANKING[\s*_]*:/i;
DF.stripRanking = (text) =>
  (text || "").split("\n").filter((line) => !RANKING_LINE.test(line)).join("\n");

// Replace whole-word mentions of `terms` ({text, ...}) in the text under `root` with the
// element `make(term)` returns. Longest terms win; text inside code stays as it is.
DF.linkMentions = function linkMentions(root, terms, make) {
  const list = terms.filter((t) => t.text).sort((a, b) => b.text.length - a.text.length);
  if (!list.length) return root;
  const esc = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const re = new RegExp("(?<![A-Za-z0-9_])(" + list.map((t) => esc(t.text)).join("|") + ")(?![A-Za-z0-9_])", "g");
  const byText = new Map(list.map((t) => [t.text, t]));
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  const nodes = [];
  while (walker.nextNode()) nodes.push(walker.currentNode);
  for (const node of nodes) {
    if (node.parentNode && node.parentNode.closest && node.parentNode.closest("code, .mention")) continue;
    const text = node.nodeValue;
    re.lastIndex = 0;
    if (!re.test(text)) continue;
    re.lastIndex = 0;
    const frag = document.createDocumentFragment();
    let last = 0;
    let m;
    while ((m = re.exec(text))) {
      if (m.index > last) frag.append(text.slice(last, m.index));
      frag.append(make(byText.get(m[1])));
      last = m.index + m[1].length;
    }
    if (last < text.length) frag.append(text.slice(last));
    node.parentNode.replaceChild(frag, node);
  }
  return root;
};

function inline(text) {
  const parts = [];
  const re = /(\*\*[^*]+\*\*|`[^`]+`)/g;
  let last = 0;
  let m;
  while ((m = re.exec(text))) {
    if (m.index > last) parts.push(text.slice(last, m.index));
    const tok = m[0];
    if (tok.startsWith("**")) parts.push(el("strong", { text: tok.slice(2, -2) }));
    else parts.push(el("code", { text: tok.slice(1, -1) }));
    last = m.index + tok.length;
  }
  if (last < text.length) parts.push(text.slice(last));
  return parts;
}

DF.markdown = function markdown(text) {
  const root = el("div", { class: "md" });
  const lines = (text || "").split("\n");
  let list = null;
  let para = [];
  const flush = () => {
    if (para.length) root.append(el("p", {}, inline(para.join(" "))));
    para = [];
  };
  for (const raw of lines) {
    const line = raw.trimEnd();
    const bullet = line.match(/^\s*[-*•]\s+(.*)$/);
    const numbered = line.match(/^\s*(\d+)[.)]\s+(.*)$/);
    const heading = line.match(/^\s*#{1,6}\s+(.*)$/);
    if (bullet || numbered) {
      flush();
      const tag = bullet ? "ul" : "ol";
      if (!list || list.tagName.toLowerCase() !== tag) {
        list = el(tag);
        root.append(list);
      }
      list.append(el("li", {}, inline(bullet ? bullet[1] : numbered[2])));
      continue;
    }
    list = null;
    if (heading) {
      flush();
      root.append(el("h4", {}, inline(heading[1])));
    } else if (!line.trim()) flush();
    else para.push(line.trim());
  }
  flush();
  return root;
};

// ── small UI pieces ──────────────────────────────────────────────────────────
DF.toast = function toast(text, kind) {
  const box = DF.$("#toast");
  if (!box) return;
  const item = el("div", { class: "toast " + (kind || ""), role: "status", text });
  box.append(item);
  setTimeout(() => item.remove(), 3500);
};

DF.button = (label, onClick, cls, extra) =>
  el("button", Object.assign({ type: "button", class: "btn " + (cls || ""), onClick }, extra || {}), label);

DF.badge = (text, cls) => el("span", { class: "badge " + (cls || ""), text });

// ── decision frame: the eigenquestion, its 2x2, the resolution and the tests ──
const RESOLUTION_NAMES = { prioritize: "Prioritize with a guardrail", sequence: "Sequence", forced_pick: "Forced pick, with a clock" };
const CORNER_NAMES = { tl: "top left", tr: "top right", bl: "bottom left", br: "bottom right" };
DF.resolutionName = (kind) => RESOLUTION_NAMES[kind] || (kind ? String(kind).replace(/_/g, " ") : "");

// frame: the record's or a contribution's frame. opts.compact for a chat bubble.
DF.frameCard = function frameCard(frame, opts) {
  opts = opts || {};
  if (!frame) return null;
  const card = el("div", { class: "frame-card" + (opts.compact ? " compact" : "") });
  const poles = frame.poles || [];
  const head = el("div", { class: "frame-head" },
    el("span", { class: "frame-eyebrow", text: opts.title || "Eigenquestion" }),
    frame.question
      ? el("strong", { class: "frame-q" },
          poles.length === 2 ? [el("span", { class: "pole pole-a", text: poles[0] }), el("span", { class: "frame-vs", text: " vs " }), el("span", { class: "pole pole-b", text: poles[1] })] : frame.question)
      : el("strong", { class: "frame-q muted", text: "No eigenquestion yet" }),
    frame.scope ? DF.badge(frame.scope === "out" ? "out of scope" : "in scope", frame.scope === "out" ? "warn" : "muted") : null);
  card.append(head);
  if (frame.scope === "out" && frame.scope_reason) card.append(el("p", { class: "small frame-scope", text: frame.scope_reason }));

  const quads = frame.quadrants || {};
  const x = frame.x_axis || [];
  const y = frame.y_axis || [];
  if (Object.keys(quads).length && x.length && y.length) {
    const cell = (key) => {
      const here = frame.current === key;
      const goal = frame.target === key && !here;
      return el("div", {
        class: "frame-cell q-" + key + (here ? " is-current" : "") + (goal ? " is-target" : ""),
        role: "cell", "aria-label": `${CORNER_NAMES[key]}: ${quads[key] || "unnamed"}${here ? ", where things stand today" : ""}${goal ? ", where the resolution heads" : ""}`,
      },
        el("span", { class: "cell-label", text: quads[key] || "–" }),
        here ? el("span", { class: "cell-tag here", text: "★ Today" }) : null,
        goal ? el("span", { class: "cell-tag goal", text: "→ Heading here" }) : null);
    };
    card.append(el("div", { class: "frame-plot" },
      el("div", { class: "frame-y", "aria-hidden": "true" }, el("span", { text: "↑ " + (y[1] || "") }), el("span", { text: y[0] || "" })),
      el("div", { class: "frame-grid", role: "table", "aria-label": `2 by 2: ${x[0]} to ${x[1]} across, ${y[0]} to ${y[1]} up` },
        el("div", { role: "row", class: "frame-row" }, cell("tl"), cell("tr")),
        el("div", { role: "row", class: "frame-row" }, cell("bl"), cell("br"))),
      el("div", { class: "frame-x", "aria-hidden": "true" }, el("span", { text: x[0] || "" }), el("span", { text: (x[1] || "") + " →" }))));
  } else if (x.length || poles.length === 2) {
    const ends = x.length === 2 ? x : poles;
    card.append(el("div", { class: "frame-line" },
      el("span", { class: "small", text: ends[0] }), el("span", { class: "frame-track", "aria-hidden": "true" }), el("span", { class: "small", text: ends[1] })));
  }
  if (frame.resolution) {
    card.append(el("div", { class: "frame-res" },
      frame.resolution_type ? el("span", { class: "badge res", text: DF.resolutionName(frame.resolution_type) }) : null,
      el("span", { text: frame.resolution })));
  }
  if (!opts.compact && (frame.cascade || []).length) {
    card.append(el("div", { class: "frame-cascade small" }, el("span", { class: "muted", text: "Settles: " }),
      ...frame.cascade.map((c) => el("span", { class: "cascade-chip", text: c }))));
  }
  const gates = Object.entries(frame.gates || {});
  if (gates.length) {
    const failed = gates.filter(([, ok]) => !ok).length;
    card.append(el("div", { class: "frame-gates small", title: failed ? `${failed} test${failed > 1 ? "s" : ""} failed` : "Every test passed" },
      el("span", { class: "muted", text: `Tests ${gates.length - failed}/${gates.length}: ` }),
      ...gates.map(([name, ok]) => el("span", { class: "gate " + (ok ? "pass" : "fail"), text: (ok ? "✓ " : "✗ ") + name }))));
  }
  return card;
};

DF.confidenceRing = function confidenceRing(value, size) {
  const s = size || 56;
  const r = s / 2 - 5;
  const c = 2 * Math.PI * r;
  const v = value === null || value === undefined ? 0 : Math.max(0, Math.min(1, value));
  return svg(
    "svg",
    { class: "ring", width: s, height: s, viewBox: `0 0 ${s} ${s}`, role: "img",
      "aria-label": "Confidence " + DF.pct(value) },
    svg("circle", { class: "ring-track", cx: s / 2, cy: s / 2, r }),
    svg("circle", {
      class: "ring-value", cx: s / 2, cy: s / 2, r,
      "stroke-dasharray": `${(c * v).toFixed(1)} ${c.toFixed(1)}`,
      transform: `rotate(-90 ${s / 2} ${s / 2})`,
    }),
    svg("text", { class: "ring-text", x: s / 2, y: s / 2 + 4, "text-anchor": "middle",
      text: DF.pct(value) })
  );
};

DF.bar = function bar(value, cls) {
  const v = value === null || value === undefined ? 0 : Math.max(0, Math.min(1, value));
  return el("span", { class: "bar " + (cls || "") },
    el("span", { class: "bar-fill", style: { width: (v * 100).toFixed(1) + "%" } }));
};

DF.modal = function modal(title, body, actions) {
  const backdrop = el("div", { class: "modal-backdrop" });
  const close = () => backdrop.remove();
  const box = el("div", { class: "modal", role: "dialog", "aria-modal": "true", "aria-label": title },
    el("div", { class: "modal-head" }, el("h2", { text: title }),
      DF.button("Close", close, "ghost small", { "aria-label": "Close" })),
    body,
    actions ? el("div", { class: "modal-actions" }, actions(close)) : null);
  backdrop.append(box);
  backdrop.addEventListener("click", (e) => { if (e.target === backdrop) close(); });
  box.addEventListener("keydown", (e) => { if (e.key === "Escape") close(); });
  document.body.append(backdrop);
  const first = box.querySelector("textarea, input, button.primary, button");
  if (first) first.focus();
  return close;
};

DF.go = (hash) => { window.location.hash = hash; };

// ── decisions, sessions and the audit log ───────────────────────────────────────
DF.STATUS_NAMES = { proposed: "Proposed", accepted: "Accepted", rejected: "Rejected", superseded: "Superseded", revisit: "Revisit" };
DF.STATUS_TONES = { proposed: "muted", accepted: "good", rejected: "bad", superseded: "muted", revisit: "warn" };
DF.OUTCOME_NAMES = { right: "Turned out right", partly: "Partly right", wrong: "Turned out wrong", unknown: "Outcome unknown" };
DF.OUTCOME_TONES = { right: "good", partly: "warn", wrong: "bad", unknown: "muted" };

DF.statusBadge = function statusBadge(decision) {
  const d = decision || {};
  const status = d.status || "proposed";
  const out = [DF.badge(DF.STATUS_NAMES[status] || status, DF.STATUS_TONES[status] || "muted")];
  const result = d.outcome && d.outcome.result;
  if (result && result !== "unknown") out.push(DF.badge(DF.OUTCOME_NAMES[result], DF.OUTCOME_TONES[result]));
  return el("span", { class: "status-badges" }, out);
};

DF.harnessName = function harnessName(h) {
  return ({ claude: "Claude Code", codex: "Codex", pi: "pi", opencode: "opencode", app: "the app", cli: "a terminal" })[h] || h || "unknown";
};

DF.auditAction = function auditAction(action) {
  return ({
    "run.saved": "Saved", "run.deleted": "Deleted", "decision.updated": "Decision changed",
    "outcome.recorded": "Outcome recorded", "feedback.updated": "Rated",
    "export.created": "Backup made", "import.applied": "Backup restored",
  })[action] || action;
};

// Session scratch space shared by views (e.g. a flow drafted in Ask, opened in the editor).
DF.scratch = {};

// Views register cleanup (timers, polling) here; the router runs it on navigation.
DF.leaveHandlers = [];
DF.onLeave = (fn) => { DF.leaveHandlers.push(fn); };
DF.runLeave = () => {
  const handlers = DF.leaveHandlers.splice(0);
  for (const fn of handlers) {
    try { fn(); } catch (e) { /* a view's cleanup must never block navigation */ }
  }
};
