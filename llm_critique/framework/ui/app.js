/* Decision flow builder. Plain JavaScript, no build step, no external requests.
 * All text from the server (persona names, model output) is inserted with textContent. */
"use strict";

const state = {
  meta: null,
  flow: null,
  primitives: {},
  validateTimer: null,
  lastValidation: null,
  run: null,
};

// ── tiny DOM helpers ─────────────────────────────────────────────────────────
function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key === "value") node.value = value;
    else if (key === "checked") node.checked = Boolean(value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}
const $ = (sel) => document.querySelector(sel);

async function api(path, body) {
  const options = body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok && !data.errors) throw new Error(data.error || response.statusText);
  return data;
}

function setStatus(text, kind = "") {
  const status = $("#status");
  status.textContent = text;
  status.className = "status " + kind;
}

// ── flow model: internal steps are {type, args}; raw YAML steps are {type: args} ──
function blankArgs(type) {
  const args = {};
  for (const field of state.primitives[type].fields) {
    if (field.kind === "agents" || field.kind === "options") args[field.name] = [];
    else if (field.kind === "steps") args[field.name] = [];
    else if (field.kind === "until") args[field.name] = { agents: [], field: "confidence", aggregate: "mean", gte: 0.8 };
    else if (field.default !== undefined && field.default !== null) args[field.name] = field.default;
    else args[field.name] = field.kind === "agent" ? "" : "";
  }
  return args;
}

function fromRawSteps(rawSteps) {
  return (rawSteps || []).map((raw) => {
    const type = Object.keys(raw || {})[0];
    const primitive = state.primitives[type];
    let value = raw[type];
    if (!primitive) return { type: type || "single", args: { agent: "" } };
    if (value === null || typeof value !== "object" || Array.isArray(value)) {
      value = { [primitive.shorthand]: value };
    }
    const args = Object.assign(blankArgs(type), JSON.parse(JSON.stringify(value)));
    if (primitive.nests_steps) args.do = fromRawSteps(value.do || []);
    return { type, args };
  });
}

function toRawSteps(steps) {
  return steps.map(({ type, args }) => {
    const out = {};
    for (const field of state.primitives[type].fields) {
      let value = args[field.name];
      if (field.kind === "steps") value = toRawSteps(value || []);
      if (value === "" || value === null || value === undefined) continue;
      if (Array.isArray(value) && value.length === 0 && !field.required) continue;
      if (!field.required && field.kind !== "int" && field.default !== undefined && value === field.default) continue;
      out[field.name] = value;
    }
    // Write the short form (e.g. `synthesize: judge`) when only the shorthand field is set.
    const shorthand = state.primitives[type].shorthand;
    const keys = Object.keys(out);
    if (shorthand && keys.length === 1 && keys[0] === shorthand) return { [type]: out[shorthand] };
    return { [type]: out };
  });
}

function rawFlow() {
  const f = state.flow;
  const agents = {};
  for (const [name, agent] of Object.entries(f.agents)) {
    const out = { model: agent.model };
    if (agent.persona) out.persona = agent.persona;
    if (agent.role) out.role = agent.role;
    if (agent.temperature !== "" && agent.temperature !== undefined && agent.temperature !== null) {
      out.temperature = Number(agent.temperature);
    }
    if (agent.max_tokens !== "" && agent.max_tokens !== undefined && agent.max_tokens !== null) {
      out.max_tokens = Number(agent.max_tokens);
    }
    agents[name] = out;
  }
  const raw = { id: f.id, name: f.name, description: f.description };
  if (f.tags && f.tags.length) raw.tags = f.tags;
  raw.agents = agents;
  raw.steps = toRawSteps(f.steps);
  raw.stop = { max_cost_usd: Number(f.stop.max_cost_usd), max_calls: Number(f.stop.max_calls) };
  return raw;
}

function loadRaw(raw) {
  const agents = {};
  for (const [name, agent] of Object.entries(raw.agents || {})) {
    agents[name] = {
      persona: agent.persona || "",
      model: agent.model || "fake",
      role: agent.role || "",
      temperature: agent.temperature ?? "",
      max_tokens: agent.max_tokens ?? "",
    };
  }
  state.flow = {
    id: raw.id || "my-flow",
    name: raw.name || "",
    description: raw.description || "",
    tags: raw.tags || [],
    agents,
    steps: fromRawSteps(raw.steps || []),
    stop: {
      max_cost_usd: (raw.stop && raw.stop.max_cost_usd) || 1.0,
      max_calls: (raw.stop && raw.stop.max_calls) || 50,
    },
  };
  renderAll();
}

function newFlow() {
  loadRaw({
    id: "my-flow",
    name: "My flow",
    description: "",
    agents: {
      analyst: { model: defaultModel(), role: "Analyze the question and recommend a decision." },
      judge: { model: defaultModel(), role: "Decide, with confidence and dissent." },
    },
    steps: [{ parallel: ["analyst"] }, { synthesize: "judge" }],
    stop: { max_cost_usd: 1.0, max_calls: 50 },
  });
}

function defaultModel() {
  const ready = state.meta.models.find((m) => m.available && m.provider !== "fake");
  return ready ? ready.alias : "fake";
}

function changed() {
  clearTimeout(state.validateTimer);
  state.validateTimer = setTimeout(validate, 250);
  renderDiagram();
}

// ── rendering: flow meta and agents ──────────────────────────────────────────
function renderMeta() {
  const f = state.flow;
  const bind = (id, obj, key, transform = (v) => v) => {
    const input = $(id);
    input.value = obj[key];
    input.oninput = () => { obj[key] = transform(input.value); changed(); };
  };
  bind("#flow-id", f, "id");
  bind("#flow-name", f, "name");
  bind("#flow-description", f, "description");
  bind("#stop-cost", f.stop, "max_cost_usd");
  bind("#stop-calls", f.stop, "max_calls");
}

function agentNames() { return Object.keys(state.flow.agents); }

function renameAgent(oldName, newName) {
  if (!newName || newName === oldName || state.flow.agents[newName]) return false;
  const rebuilt = {};
  for (const [name, agent] of Object.entries(state.flow.agents)) rebuilt[name === oldName ? newName : name] = agent;
  state.flow.agents = rebuilt;
  const swap = (steps) => steps.forEach((step) => {
    for (const field of state.primitives[step.type].fields) {
      const value = step.args[field.name];
      if (field.kind === "agent" && value === oldName) step.args[field.name] = newName;
      if (field.kind === "agents") step.args[field.name] = value.map((a) => (a === oldName ? newName : a));
      if (field.kind === "until") value.agents = value.agents.map((a) => (a === oldName ? newName : a));
      if (field.kind === "steps") swap(value);
    }
  });
  swap(state.flow.steps);
  return true;
}

function renderAgents() {
  const box = $("#agents");
  box.replaceChildren();
  for (const [name, agent] of Object.entries(state.flow.agents)) {
    const personaSelect = el("select", {
      onchange: (e) => { agent.persona = e.target.value; changed(); },
    }, el("option", { value: "", text: "(none: plain model)" }),
      state.meta.personas.map((p) => el("option", { value: p.key, text: p.name, selected: p.key === agent.persona })));
    personaSelect.value = agent.persona;

    const modelSelect = el("select", { onchange: (e) => { agent.model = e.target.value; changed(); } },
      state.meta.models.map((m) => el("option", {
        value: m.alias,
        text: `${m.alias} (${m.provider})${m.available ? "" : " - no key"}`,
      })));
    modelSelect.value = agent.model;

    const nameInput = el("input", { type: "text", value: name, spellcheck: "false" });
    nameInput.onchange = () => {
      const next = nameInput.value.trim();
      if (!renameAgent(name, next)) nameInput.value = name;
      renderAll();
    };

    box.append(el("div", { class: "card" },
      el("div", { class: "card-head" },
        el("label", { class: "grow" }, "Name", nameInput),
        el("button", { type: "button", class: "danger small", text: "Remove",
          onclick: () => { delete state.flow.agents[name]; renderAll(); } })),
      el("div", { class: "row" },
        el("label", {}, "Persona", personaSelect),
        el("label", {}, "Model", modelSelect)),
      el("label", {}, "Role in this flow",
        el("textarea", { rows: 2, value: agent.role, oninput: (e) => { agent.role = e.target.value; changed(); } })),
      el("div", { class: "row" },
        el("label", {}, "Temperature",
          el("input", { type: "number", min: 0, max: 2, step: 0.1, value: agent.temperature, placeholder: "default",
            oninput: (e) => { agent.temperature = e.target.value; changed(); } })),
        el("label", {}, "Max output tokens",
          el("input", { type: "number", min: 64, step: 64, value: agent.max_tokens, placeholder: "model default",
            oninput: (e) => { agent.max_tokens = e.target.value; changed(); } })))));
  }
}

$("#add-agent").addEventListener("click", () => {
  let index = agentNames().length + 1;
  while (state.flow.agents[`agent_${index}`]) index += 1;
  state.flow.agents[`agent_${index}`] = { persona: "", model: defaultModel(), role: "", temperature: "", max_tokens: "" };
  renderAll();
});

// ── rendering: steps (recursive) ─────────────────────────────────────────────
function agentPicker(selected, onPick, placeholder = "Choose agent") {
  const select = el("select", { onchange: (e) => onPick(e.target.value) },
    el("option", { value: "", text: placeholder }),
    agentNames().map((a) => el("option", { value: a, text: a })));
  select.value = selected || "";
  return select;
}

function agentsEditor(list, onChange) {
  const chips = el("div", { class: "chips" });
  list.forEach((agent, index) => {
    chips.append(el("span", { class: "chip" }, agent,
      index > 0 ? el("button", { type: "button", class: "chip-btn", title: "Move earlier", text: "<",
        onclick: () => { [list[index - 1], list[index]] = [list[index], list[index - 1]]; onChange(); } }) : null,
      el("button", { type: "button", class: "chip-btn", title: "Remove", text: "x",
        onclick: () => { list.splice(index, 1); onChange(); } })));
  });
  const remaining = agentNames().filter((a) => !list.includes(a));
  const add = el("select", { onchange: (e) => { if (e.target.value) { list.push(e.target.value); onChange(); } } },
    el("option", { value: "", text: "+ add agent" }), remaining.map((a) => el("option", { value: a, text: a })));
  return el("div", { class: "agents-editor" }, chips, remaining.length ? add : null);
}

function fieldEditor(step, field, rerender) {
  const args = step.args;
  const label = field.name === "for" ? "for (argues for)" : field.name.replaceAll("_", " ");
  const wrap = (control) => el("label", {}, label + (field.required ? "" : " (optional)"), control);
  switch (field.kind) {
    case "agent":
      return wrap(agentPicker(args[field.name], (v) => { args[field.name] = v; changed(); }));
    case "agents":
      if (!Array.isArray(args[field.name])) args[field.name] = [];
      return wrap(agentsEditor(args[field.name], () => { rerender(); changed(); }));
    case "int":
    case "float":
      return wrap(el("input", { type: "number", value: args[field.name] ?? "", step: field.kind === "int" ? 1 : 0.05,
        oninput: (e) => { args[field.name] = e.target.value === "" ? "" : Number(e.target.value); changed(); } }));
    case "choice":
      return wrap(el("select", { onchange: (e) => { args[field.name] = e.target.value; changed(); } },
        (field.choices || []).map((c) => el("option", { value: c, text: c, selected: c === args[field.name] }))));
    case "options":
      return wrap(el("input", { type: "text", value: (args[field.name] || []).join(", "), placeholder: "go, no-go, defer",
        oninput: (e) => { args[field.name] = e.target.value.split(",").map((s) => s.trim()).filter(Boolean); changed(); } }));
    case "until": {
      const until = args[field.name];
      return el("fieldset", { class: "until" }, el("legend", { text: "until" }),
        el("label", {}, "agents", agentsEditor(until.agents, () => { rerender(); changed(); })),
        el("div", { class: "row" },
          el("label", {}, "field", el("select", { onchange: (e) => { until.field = e.target.value; changed(); } },
            ["confidence", "score"].map((c) => el("option", { value: c, text: c, selected: c === until.field })))),
          el("label", {}, "aggregate", el("select", { onchange: (e) => { until.aggregate = e.target.value; changed(); } },
            ["mean", "min"].map((c) => el("option", { value: c, text: c, selected: c === until.aggregate })))),
          el("label", {}, "at least", el("input", { type: "number", min: 0, max: 1, step: 0.05, value: until.gte,
            oninput: (e) => { until.gte = Number(e.target.value); changed(); } }))));
    }
    case "steps":
      return el("div", { class: "nested" }, el("div", { class: "nested-label", text: "repeat these steps" }),
        stepsEditor(args[field.name]));
    default:
      return wrap(el("textarea", { rows: 2, value: args[field.name] || "", placeholder: "default instruction",
        oninput: (e) => { args[field.name] = e.target.value; changed(); } }));
  }
}

function stepsEditor(steps) {
  const container = el("div", { class: "steps" });
  const rerender = () => { container.replaceWith(stepsEditor(steps)); };
  steps.forEach((step, index) => {
    const primitive = state.primitives[step.type];
    const typeSelect = el("select", {
      onchange: (e) => { steps[index] = { type: e.target.value, args: blankArgs(e.target.value) }; rerender(); changed(); },
    }, Object.keys(state.primitives).map((p) => el("option", { value: p, text: p, selected: p === step.type })));
    const move = (delta) => {
      const target = index + delta;
      if (target < 0 || target >= steps.length) return;
      [steps[index], steps[target]] = [steps[target], steps[index]];
      rerender(); changed();
    };
    const card = el("div", { class: "card step" },
      el("div", { class: "card-head" },
        el("span", { class: "step-number", text: String(index + 1) }),
        typeSelect,
        el("span", { class: "grow" }),
        el("button", { type: "button", class: "small", title: "Move up", text: "Up", onclick: () => move(-1) }),
        el("button", { type: "button", class: "small", title: "Move down", text: "Down", onclick: () => move(1) }),
        el("button", { type: "button", class: "small danger", text: "Remove",
          onclick: () => { steps.splice(index, 1); rerender(); changed(); } })),
      el("p", { class: "hint", text: primitive ? primitive.description : "" }));
    if (primitive) {
      for (const field of primitive.fields) card.append(fieldEditor(step, field, rerender));
    }
    container.append(card);
  });
  const addSelect = el("select", {
    onchange: (e) => {
      if (!e.target.value) return;
      steps.push({ type: e.target.value, args: blankArgs(e.target.value) });
      rerender(); changed();
    },
  }, el("option", { value: "", text: "+ add step" }),
    Object.values(state.primitives).map((p) => el("option", { value: p.name, text: `${p.name}: ${p.description}` })));
  container.append(addSelect);
  return container;
}

function renderSteps() {
  $("#steps").replaceChildren(stepsEditor(state.flow.steps));
}

// ── diagram ──────────────────────────────────────────────────────────────────
const SVG = "http://www.w3.org/2000/svg";
function svg(tag, attrs = {}, text) {
  const node = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  return node;
}

function columnsFor(steps, columns, groups, depth = 0) {
  for (const { type, args } of steps) {
    const node = (agent, kind = "agent") => ({ label: agent || "?", agent, kind });
    if (type === "single" || type === "synthesize") {
      columns.push({ title: type, nodes: [node(args.agent, type === "synthesize" ? "synth" : "agent")] });
    } else if (type === "sequential") {
      (args.agents.length ? args.agents : ["?"]).forEach((a, i) => columns.push({ title: i === 0 ? "sequential" : "", nodes: [node(a)] }));
    } else if (type === "parallel") {
      columns.push({ title: "parallel", nodes: (args.agents.length ? args.agents : ["?"]).map((a) => node(a)) });
    } else if (type === "debate_judge") {
      const sides = [...(args.for || []).map((a) => ({ ...node(a, "pro"), sub: "for" })),
        ...(args.against || []).map((a) => ({ ...node(a, "con"), sub: "against" }))];
      columns.push({ title: `debate x${args.rounds || 1}`, nodes: sides.length ? sides : [node("?")] });
      columns.push({ title: "judge", nodes: [node(args.judge, "synth")] });
    } else if (type === "vote") {
      columns.push({ title: "vote", nodes: (args.agents.length ? args.agents : ["?"]).map((a) => node(a)) });
      const tally = { label: "tally", kind: "tally", sub: (args.options || []).join(" / ") };
      columns.push({ title: args.tie_break ? `tie-break: ${args.tie_break}` : "", nodes: [tally] });
    } else if (type === "iterate_until") {
      const start = columns.length;
      columnsFor(args.do || [], columns, groups, depth + 1);
      const until = args.until || {};
      groups.push({ start, end: columns.length - 1, depth,
        label: `repeat up to ${args.max || 3}x until ${until.aggregate || "mean"} ${until.field || "confidence"} of ${(until.agents || []).join(", ") || "?"} >= ${until.gte}` });
    }
  }
}

function renderDiagram() {
  const host = $("#diagram");
  const columns = [{ title: "", nodes: [{ label: "Question", kind: "io" }] }];
  const groups = [];
  columnsFor(state.flow.steps, columns, groups);
  columns.push({ title: "", nodes: [{ label: "Decision", kind: "io" }] });

  const W = 150, H = 44, GAP_X = 46, GAP_Y = 18, TOP = 64, LEFT = 16;
  const tallest = Math.max(...columns.map((c) => c.nodes.length));
  const height = TOP + tallest * (H + GAP_Y) + 40;
  const width = LEFT * 2 + columns.length * W + (columns.length - 1) * GAP_X;
  const root = svg("svg", { viewBox: `0 0 ${width} ${height}`, width, height, role: "img",
    "aria-label": "Flow diagram" });
  const defs = svg("defs");
  const marker = svg("marker", { id: "arrow", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" });
  marker.append(svg("path", { d: "M0,0 L10,5 L0,10 z", class: "arrowhead" }));
  defs.append(marker);
  root.append(defs);

  const positions = columns.map((column, ci) => {
    const x = LEFT + ci * (W + GAP_X);
    const offset = ((tallest - column.nodes.length) * (H + GAP_Y)) / 2;
    return column.nodes.map((_, ni) => ({ x, y: TOP + offset + ni * (H + GAP_Y) }));
  });

  for (const group of groups) {
    const x1 = positions[group.start][0].x - 10 - group.depth * 4;
    const x2 = positions[group.end][0].x + W + 10 + group.depth * 4;
    const y1 = TOP - 30 + group.depth * 6;
    const y2 = height - 14 - group.depth * 6;
    root.append(svg("rect", { x: x1, y: y1, width: x2 - x1, height: y2 - y1, rx: 10, class: "loop" }));
    root.append(svg("text", { x: x1 + 8, y: y2 - 8, class: "loop-label" }, group.label));
  }

  for (let ci = 0; ci < columns.length - 1; ci += 1) {
    for (const a of positions[ci]) {
      for (const b of positions[ci + 1]) {
        const x1 = a.x + W, y1 = a.y + H / 2, x2 = b.x, y2 = b.y + H / 2;
        const mid = (x1 + x2) / 2;
        root.append(svg("path", { d: `M${x1},${y1} C${mid},${y1} ${mid},${y2} ${x2 - 2},${y2}`, class: "edge", "marker-end": "url(#arrow)" }));
      }
    }
  }

  columns.forEach((column, ci) => {
    if (column.title) root.append(svg("text", { x: positions[ci][0].x, y: TOP - 40 + 18, class: "col-title" }, column.title));
    column.nodes.forEach((node, ni) => {
      const { x, y } = positions[ci][ni];
      const g = svg("g", { class: `node ${node.kind}` });
      if (node.agent) g.dataset.agent = node.agent;
      g.append(svg("rect", { x, y, width: W, height: H, rx: 8 }));
      const agent = node.agent && state.flow.agents[node.agent];
      const sub = node.sub || (agent ? (agent.persona || "plain") + " / " + agent.model : "");
      g.append(svg("text", { x: x + 10, y: y + (sub ? 18 : 27), class: "node-label" }, truncate(node.label, 20)));
      if (sub) g.append(svg("text", { x: x + 10, y: y + 34, class: "node-sub" }, truncate(sub, 24)));
      root.append(g);
    });
  });
  host.replaceChildren(root);
  applyRunHighlights();
}

function truncate(text, n) { text = String(text); return text.length > n ? text.slice(0, n - 1) + "…" : text; }

// ── validation, YAML, save ───────────────────────────────────────────────────
async function validate() {
  const data = await api("/api/validate", { flow: rawFlow() });
  state.lastValidation = data;
  const errors = $("#errors");
  errors.replaceChildren();
  if (!data.ok) {
    errors.append(el("strong", { text: "Fix before running or saving:" }),
      el("ul", {}, data.errors.map((e) => el("li", { text: e }))));
    setStatus(`${data.errors.length} problem(s)`, "bad");
  } else {
    setStatus("Valid", "good");
  }
  if (document.activeElement !== $("#yaml")) $("#yaml").value = data.yaml;
  const est = data.estimate;
  $("#estimate").textContent = est
    ? `Up to ${est.max_calls} model calls. Rough cost ${est.rough_cost_usd === null ? "unknown (some prices not recorded)" : "$" + est.rough_cost_usd.toFixed(2)}, assuming ${est.assumed_tokens_per_call.input} input and ${est.assumed_tokens_per_call.output} output tokens per call.`
    : "";
  updateModelNote();
}

function updateModelNote() {
  const missing = new Set();
  for (const agent of Object.values(state.flow.agents)) {
    const model = state.meta.models.find((m) => m.alias === agent.model);
    if (model && !model.available) missing.add(model.key_env);
  }
  $("#model-note").textContent = missing.size && !$("#use-fake").checked
    ? `Missing API keys: ${[...missing].join(", ")}. Set them in the environment before starting the builder, or use the fake model.`
    : "";
}

$("#apply-yaml").addEventListener("click", async () => {
  const data = await api("/api/parse-yaml", { yaml: $("#yaml").value });
  if (data.flow && typeof data.flow === "object") {
    loadRaw(data.flow);
    setStatus("YAML applied", data.ok ? "good" : "bad");
  } else {
    setStatus("YAML did not parse", "bad");
    $("#errors").replaceChildren(el("ul", {}, (data.errors || []).map((e) => el("li", { text: e }))));
  }
});

$("#save-flow").addEventListener("click", async () => {
  const data = await api("/api/flows", { flow: rawFlow() });
  if (data.ok) {
    setStatus(`Saved to ${data.path}`, "good");
    await refreshFlowList(state.flow.id);
  } else {
    setStatus("Not saved: fix the problems listed", "bad");
  }
});

$("#new-flow").addEventListener("click", newFlow);

async function refreshFlowList(selected) {
  const meta = await api("/api/meta");
  state.meta.flows = meta.flows;
  const picker = $("#flow-picker");
  picker.replaceChildren(el("option", { value: "", text: "Choose a flow" }),
    ...meta.flows.map((f) => el("option", { value: f.id, text: `${f.name} (${f.origin})` })));
  picker.value = selected || "";
}

$("#flow-picker").addEventListener("change", async (e) => {
  if (!e.target.value) return;
  const data = await api(`/api/flows/${encodeURIComponent(e.target.value)}`);
  loadRaw(data.flow);
});

// ── tabs ─────────────────────────────────────────────────────────────────────
document.querySelectorAll(".tab").forEach((tab) => tab.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t === tab));
  document.querySelectorAll(".tabpane").forEach((p) => p.classList.toggle("hidden", p.dataset.pane !== tab.dataset.tab));
}));

// ── run ──────────────────────────────────────────────────────────────────────
$("#use-fake").addEventListener("change", updateModelNote);

$("#run-flow").addEventListener("click", async () => {
  const output = $("#run-output");
  output.replaceChildren();
  const data = await api("/api/run", { flow: rawFlow(), question: $("#question").value, fake: $("#use-fake").checked });
  if (!data.ok) {
    output.append(el("div", { class: "errors" }, el("ul", {}, (data.errors || []).map((e) => el("li", { text: e })))));
    return;
  }
  state.run = { id: data.run_id, next: 0, active: new Set(), done: new Set(), errored: new Set() };
  const log = el("ol", { class: "event-log" });
  output.append(el("h3", { text: "Live log" }), log, el("div", { id: "record" }));
  $("#run-flow").disabled = true;
  document.querySelector('.tab[data-tab="diagram"]').click();
  poll(log);
});

async function poll(log) {
  const run = state.run;
  const data = await api(`/api/runs/${run.id}?since=${run.next}`);
  run.next = data.next;
  for (const event of data.events) {
    const d = event.data;
    if (event.type === "agent_started") run.active.add(d.agent);
    if (event.type === "agent_completed") { run.active.delete(d.agent); run.done.add(d.agent); }
    if (event.type === "agent_error") { run.active.delete(d.agent); run.errored.add(d.agent); }
    const line = describeEvent(event);
    if (line) log.append(el("li", { class: event.type, text: line }));
  }
  applyRunHighlights();
  if (data.status === "running") {
    setTimeout(() => poll(log), 400);
    return;
  }
  $("#run-flow").disabled = false;
  if (data.error) {
    $("#record").replaceChildren(el("div", { class: "errors", text: data.error }));
  } else {
    renderRecord(data.record);
    document.querySelector('.tab[data-tab="run"]').click();
  }
}

function describeEvent(event) {
  const d = event.data;
  const pct = (v) => (v === null || v === undefined ? "n/a" : v.toFixed(2));
  switch (event.type) {
    case "agent_started": return `${d.agent} started on ${d.model}${d.iteration ? ` (iteration ${d.iteration})` : ""}`;
    case "agent_completed": return `${d.agent} done in ${(d.duration_ms / 1000).toFixed(1)}s: ${d.recommendation || "no recommendation line"} (confidence ${pct(d.confidence)}, score ${pct(d.score)})`;
    case "agent_error": return `${d.agent} failed: ${d.error}`;
    case "iteration_completed": return `iteration ${d.iteration}: measured ${pct(d.measured)} against ${d.threshold}${d.met ? ", threshold met" : ""}`;
    case "vote_tallied": return `vote: ${Object.entries(d.tally).map(([k, v]) => `${k} ${v}`).join(", ")}${d.winner ? `, winner ${d.winner}` : ", tie"}`;
    case "budget_exceeded": return `stopped: ${d.reason}`;
    case "run_completed": return `finished: ${d.stop_reason}`;
    default: return "";
  }
}

function applyRunHighlights() {
  if (!state.run) return;
  document.querySelectorAll("#diagram .node").forEach((node) => {
    const agent = node.dataset.agent;
    node.classList.toggle("active", state.run.active.has(agent));
    node.classList.toggle("done", state.run.done.has(agent) && !state.run.active.has(agent));
    node.classList.toggle("failed", state.run.errored.has(agent));
  });
}

function renderRecord(record) {
  const money = (v) => "$" + Number(v || 0).toFixed(4);
  const box = $("#record");
  const facts = el("dl", { class: "facts" },
    el("dt", { text: "Recommendation" }), el("dd", { class: "big", text: record.recommendation || "none parsed" }),
    el("dt", { text: "Confidence" }), el("dd", { text: record.confidence === null ? "n/a" : record.confidence.toFixed(2) }),
    el("dt", { text: "Decided by" }), el("dd", { text: record.decided_by || "n/a" }),
    el("dt", { text: "Stop reason" }), el("dd", { text: record.stop_reason }),
    el("dt", { text: "Calls, tokens, cost" }),
    el("dd", { text: `${record.calls} calls, ${record.input_tokens + record.output_tokens} tokens, ${money(record.cost_usd)}${record.cost_complete ? "" : " (some prices unknown)"}` }),
    el("dt", { text: "Duration" }), el("dd", { text: `${(record.duration_ms / 1000).toFixed(1)}s` }));
  const positions = el("table", { class: "positions" },
    el("thead", {}, el("tr", {}, ["Agent", "Persona", "Model", "Recommendation", "Confidence"].map((h) => el("th", { text: h })))),
    el("tbody", {}, record.positions.map((p) => el("tr", { class: record.dissent.some((d) => d.agent === p.agent) ? "dissent" : "" },
      el("td", { text: p.agent }), el("td", { text: p.persona || "plain" }), el("td", { text: p.model }),
      el("td", { text: p.recommendation || "" }), el("td", { text: p.confidence === null ? "" : p.confidence.toFixed(2) })))));
  const contributions = record.contributions.map((c, i) => el("details", {},
    el("summary", { text: `${i + 1}. ${c.agent} (${c.primitive}${c.iteration ? `, iteration ${c.iteration}` : ""}) ${c.status === "ok" ? "" : "- " + c.status}` }),
    el("pre", { text: c.text || c.error || "" })));
  const parts = [el("h3", { text: "Decision record" }), facts,
    el("h4", { text: "Positions" + (record.dissent.length ? " (dissent highlighted)" : "") }), positions];
  if (record.rationale) {
    parts.push(el("h4", { text: "Rationale" }), el("pre", { class: "rationale", text: record.rationale }));
  }
  parts.push(el("h4", { text: "All contributions" }), ...contributions);
  box.replaceChildren(...parts);
}

// ── boot ─────────────────────────────────────────────────────────────────────
function renderAll() {
  renderMeta();
  renderAgents();
  renderSteps();
  renderDiagram();
  validate();
}

(async function boot() {
  state.meta = await api("/api/meta");
  for (const primitive of state.meta.primitives) state.primitives[primitive.name] = primitive;
  $("#use-fake").checked = !state.meta.models.some((m) => m.available && m.provider !== "fake");
  await refreshFlowList("design-debate");
  if (state.meta.flows.some((f) => f.id === "design-debate")) {
    const data = await api("/api/flows/design-debate");
    loadRaw(data.flow);
  } else {
    newFlow();
  }
})().catch((error) => setStatus(`Could not load: ${error.message}`, "bad"));
