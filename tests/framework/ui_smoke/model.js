// Pure checks of the UI's flow model (layout.js), no DOM needed.
// Usage: node model.js <ui dir> <server base url>
"use strict";
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const [uiDir, BASE] = process.argv.slice(2);
const failures = [];
const check = (ok, message) => { if (!ok) failures.push(message); };

const ctx = { console };
ctx.window = ctx;
vm.createContext(ctx);
// util.js only defines helpers at load time; give it the few globals it names.
ctx.document = { querySelector: () => null, createElement: () => ({}), createElementNS: () => ({}), createTextNode: () => ({}) };
ctx.Node = function Node() {};
for (const file of ["util.js", "layout.js"]) {
  vm.runInContext(fs.readFileSync(path.join(uiDir, file), "utf8"), ctx, { filename: file });
}
const DF = ctx.DF;

const diff = (a, b, at = "") => {
  if (typeof a !== typeof b || Array.isArray(a) !== Array.isArray(b)) return [`${at}: ${JSON.stringify(a)} vs ${JSON.stringify(b)}`];
  if (a && typeof a === "object") {
    return [...new Set([...Object.keys(a), ...Object.keys(b)])].flatMap((k) => diff(a[k], b[k], `${at}.${k}`));
  }
  return a === b ? [] : [`${at}: ${JSON.stringify(a)} vs ${JSON.stringify(b)}`];
};

const overlaps = (a, b) => a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;

(async () => {
  const meta = await (await fetch(BASE + "/api/meta")).json();
  DF.state.meta = meta;
  for (const p of meta.primitives) DF.state.primitives[p.name] = p;
  check(meta.flows.length >= 7, `only ${meta.flows.length} flows`);

  for (const f of meta.flows) {
    const raw = f.raw;
    const flow = DF.fromRaw(raw);
    const back = JSON.parse(JSON.stringify(DF.toRaw(flow)));
    const strip = (r) => ({ ...r, stop: undefined, description: r.description || undefined, tags: (r.tags || []).length ? r.tags : undefined, use_when: r.use_when || undefined });
    const changes = diff(strip(raw), strip(back));
    check(changes.length === 0, `${f.id}: round trip changed ${changes.slice(0, 3).join("; ")}`);

    const layout = DF.layoutFlow(flow);
    let steps = 0;
    let loops = 0;
    DF.walk(flow.steps, "steps", (s) => { if (s.type === "iterate_until") loops++; else steps++; });
    check(layout.nodes.length === steps, `${f.id}: ${layout.nodes.length} nodes for ${steps} steps`);
    check(layout.frames.length === loops, `${f.id}: ${layout.frames.length} frames for ${loops} loops`);
    for (let i = 0; i < layout.nodes.length; i++) {
      for (let j = i + 1; j < layout.nodes.length; j++) {
        check(!overlaps(layout.nodes[i], layout.nodes[j]), `${f.id}: ${layout.nodes[i].path} overlaps ${layout.nodes[j].path}`);
      }
    }
    for (const n of layout.nodes) {
      check(n.x >= 0 && n.y >= 0 && n.x + n.w <= layout.width && n.y + n.h <= layout.height, `${f.id}: ${n.path} is outside the canvas`);
      check(DF.findStep(flow.steps, n.path) === n.step, `${f.id}: findStep(${n.path}) lost the step`);
    }
    // the paths the canvas uses must be the engine's paths, so replays can light them up
    const res = await fetch(BASE + "/api/validate", { method: "POST", headers: { "Content-Type": "application/json", Origin: BASE }, body: JSON.stringify({ flow: raw }) });
    check((await res.json()).ok, `${f.id}: not valid`);
  }

  // editing helpers keep the model consistent
  const flow = DF.fromRaw(meta.flows.find((f) => f.id === "f3ead-cycle").raw);
  const loopPath = flow.steps.map((s, i) => (s.type === "iterate_until" ? `steps[${i}]` : null)).find(Boolean);
  const inner = `${loopPath}.iterate_until.do[0]`;
  const where = DF.locate(flow, inner);
  check(where && where.list === DF.findStep(flow.steps, loopPath).args.do && where.index === 0, "locate() inside a loop");
  check(DF.locate(flow, "steps[0]").list === flow.steps, "locate() at the top level");

  if (failures.length) { console.log(failures.join("\n")); process.exit(1); }
  console.log("ui model ok");
})().catch((e) => { console.log(e.stack || e); process.exit(1); });
