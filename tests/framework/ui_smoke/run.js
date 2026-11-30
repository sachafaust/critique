// Smoke test for the flow builder UI. Usage: node run.js index.html app.js http://127.0.0.1:PORT
// Loads app.js against a tiny DOM stand-in and a live server, then exercises the builder.
"use strict";
const fs = require("fs");
const vm = require("vm");
const { document, Node_ } = require("./dom.js");

const [htmlPath, appPath, BASE] = process.argv.slice(2);
const failures = [];
const check = (ok, message) => { if (!ok) failures.push(message); };
const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

// Build the page from index.html with a crude parser that is enough for that static file.
const body = document.createElement("body");
document.append(body);
(function parse(src, parent) {
  const re = /<(\/?)([a-zA-Z0-9]+)([^>]*?)(\/?)>|([^<]+)/g;
  const stack = [parent];
  const voids = new Set(["input", "meta", "link", "br", "img"]);
  let m;
  while ((m = re.exec(src))) {
    if (m[5]) { if (m[5].trim()) stack[stack.length - 1].append(m[5]); continue; }
    const [, close, rawTag, attrs] = m;
    const tag = rawTag.toLowerCase();
    if (["html", "head", "body", "title", "script", "meta", "link"].includes(tag)) continue;
    if (close) { stack.pop(); continue; }
    const node = document.createElement(tag);
    for (const a of attrs.matchAll(/([\w-]+)(?:="([^"]*)")?/g)) {
      if (a[1] === "checked") node.checked = true; else node.setAttribute(a[1], a[2] ?? "");
    }
    stack[stack.length - 1].append(node);
    if (!voids.has(tag) && !m[4]) stack.push(node);
  }
})(fs.readFileSync(htmlPath, "utf8").replace(/<!doctype[^>]*>/i, "").replace(/<!--[\s\S]*?-->/g, ""), body);

const ctx = {
  document, Node: Node_, console, setTimeout, clearTimeout, URLSearchParams,
  fetch: (path, options = {}) => fetch(BASE + path, { ...options, headers: { ...(options.headers || {}), Origin: BASE } }),
  alert: () => {}, confirm: () => true, prompt: () => "",
};
ctx.window = ctx;
vm.createContext(ctx);
process.on("unhandledRejection", (error) => failures.push("unhandled: " + (error.stack || error)));

const diff = (a, b, path = "") => {
  if (typeof a !== typeof b || Array.isArray(a) !== Array.isArray(b)) return [`${path}: ${JSON.stringify(a)} vs ${JSON.stringify(b)}`];
  if (a && typeof a === "object") {
    return [...new Set([...Object.keys(a), ...Object.keys(b)])].flatMap((k) => diff(a[k], b[k], `${path}.${k}`));
  }
  return a === b ? [] : [`${path}: ${JSON.stringify(a)} vs ${JSON.stringify(b)}`];
};

const pick = async (id) => {
  const picker = $("#flow-picker");
  picker.value = id;
  picker.dispatch("change");
  await wait(400);
};

(async () => {
  vm.runInContext(fs.readFileSync(appPath, "utf8"), ctx);
  await wait(1200);
  check($("#status").textContent === "Valid", `boot status was "${$("#status").textContent}"`);
  check($$("#diagram .node").length > 2, "diagram did not render");
  const ids = $$("#flow-picker option").map((o) => o.value).filter(Boolean);
  check(ids.includes("design-debate") && ids.length >= 7, `flow picker had ${ids.join(",")}`);

  // Every flow loads, renders and round-trips through the builder model unchanged.
  for (const id of ids) {
    await pick(id);
    check($("#status").textContent === "Valid", `${id}: status "${$("#status").textContent}"`);
    const raw = (await (await ctx.fetch(`/api/flows/${id}`)).json()).flow;
    const back = ctx.rawFlow();
    const changes = diff({ ...raw, stop: undefined }, { ...back, stop: undefined });
    check(changes.length === 0, `${id}: round trip changed ${changes.join("; ")}`);
  }
  await pick("f3ead-cycle");
  check($$("#diagram .loop").length === 1, "f3ead-cycle diagram has no loop box");

  // Build steps from scratch with the controls; validation should flag the empty fields.
  $("#new-flow").click();
  await wait(500);
  check($("#status").textContent === "Valid", "new flow is not valid");
  $("#add-agent").click();
  await wait(300);
  check($$("#agents .card").length === 3, "add agent did not add a card");
  const addStep = (type) => {
    const select = $$("#steps select")
      .filter((s) => (s.querySelector("option") || {}).textContent === "+ add step").pop();
    select.value = type;
    select.dispatch("change", { target: select });
  };
  for (const type of ["vote", "iterate_until", "debate_judge"]) { addStep(type); await wait(50); }
  await wait(500);
  check($$("#steps .step").length === 5, "steps were not added");
  check($("#status").className.includes("bad"), "empty step fields were not flagged");

  // Run a built-in flow with the fake model and render the decision record.
  await pick("panel-vote");
  $("#question").value = "Should we adopt weekly incident reviews?";
  $("#use-fake").checked = true;
  $("#run-flow").click();
  for (let i = 0; i < 60 && !document.querySelector("#record .facts"); i += 1) await wait(200);
  check(Boolean(document.querySelector("#record .facts")), "no decision record rendered");
  check($$(".event-log li").length > 3, "event log is empty");
  check($("#yaml").value.startsWith("id: panel-vote"), "YAML tab does not show the flow");

  if (failures.length) { console.log(failures.join("\n")); process.exit(1); }
  console.log("ui smoke ok");
  process.exit(0);
})().catch((error) => { console.log(error.stack || error); process.exit(1); });
