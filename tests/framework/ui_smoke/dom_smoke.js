// DOM smoke test of the decision-flow UI against a running server, in jsdom.
// Usage: node dom_smoke.js http://127.0.0.1:PORT/   (needs jsdom: npm install jsdom, or set NODE_PATH)
let JSDOM, VirtualConsole;
try { ({ JSDOM, VirtualConsole } = require("jsdom")); } catch (e) { if (process.argv[2] === "--check") process.exit(3); throw e; }
if (process.argv[2] === "--check") process.exit(0);
const BASE = process.argv[2] || "http://127.0.0.1:8799/";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const errors = [];

async function api(path, body) {
  const r = await fetch(new URL(path, BASE), body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  return r.json();
}

async function open() {
  const vc = new VirtualConsole();
  vc.on("error", (e) => errors.push("console.error: " + e));
  vc.on("jsdomError", (e) => errors.push("jsdom: " + (e.stack || e.message)));
  const html = await (await fetch(BASE)).text();
  const dom = new JSDOM(html, {
    url: BASE, runScripts: "dangerously", resources: "usable", pretendToBeVisual: true, virtualConsole: vc,
    beforeParse(w) {
      w.fetch = (u, o) => fetch(new URL(u, BASE), o);
      w.Element.prototype.scrollIntoView = function () {};
      w.CSS = { escape: (x) => String(x).replace(/[^a-zA-Z0-9_-]/g, (c) => "\\" + c) };
      w.matchMedia = () => ({ matches: false, addEventListener() {} });
      w.addEventListener("error", (e) => errors.push("window error: " + e.message));
      w.addEventListener("unhandledrejection", (e) => errors.push("rejection: " + (e.reason && e.reason.stack || e.reason)));
    },
  });
  await new Promise((r) => dom.window.document.addEventListener("DOMContentLoaded", r));
  await sleep(300);
  return dom.window;
}

async function go(w, hash, wait) {
  w.location.hash = hash;
  await sleep(wait || 500);
  return w.document.querySelector("#view");
}

function check(cond, msg) { if (!cond) errors.push("check failed: " + msg); else console.log("ok -", msg); }

(async () => {
  const flows = (await api("/api/meta")).flows;
  const flow = flows.find((f) => f.id === "panel-vote") || flows[0];
  const loopFlow = flows.find((f) => JSON.stringify(f.raw).includes("iterate_until"));
  const debate = flows.find((f) => JSON.stringify(f.raw).includes("debate_judge"));
  const q = "Should we migrate billing to managed Postgres before Q3?";
  const run1 = await api("/api/run", { flow: flow.raw, question: q, fake: true });
  check(run1.ok, "rehearsal started " + run1.run_id);

  const w = await open();
  let v = await go(w, "#/ask");
  check(v.querySelector(".ask-hero h1"), "ask hero renders");
  check(v.querySelectorAll(".example").length === 3, "ask examples render");
  v.querySelector(".example").dispatchEvent(new w.MouseEvent("click", { bubbles: true }));
  await sleep(800);
  check(v.querySelectorAll(".candidate").length >= 1, "ask shows candidate flows: " + v.querySelectorAll(".candidate").length);
  check(/fit/i.test(v.textContent), "ask explains fit");

  v = await go(w, "#/library");
  check(v.querySelectorAll(".flow-card").length === flows.length, "library shows every flow");
  check(v.querySelector(".flow-card svg.flow-svg"), "library thumbnails draw");

  v = await go(w, `#/flow/${loopFlow.id}`, 900);
  check(v.querySelector(".editor .flow-svg .frame"), "editor draws the loop frame");
  check(/Ready to run/.test(v.querySelector(".pill").textContent), "editor validates: " + v.querySelector(".pill").textContent);
  const node = v.querySelector(".flow-svg .node");
  node.dispatchEvent(new w.MouseEvent("click", { bubbles: true }));
  await sleep(200);
  check(v.querySelector(".inspector .insp-kicker"), "selecting a node opens the inspector");

  v = await go(w, "#/flow/new", 900);
  check(v.querySelectorAll(".flow-svg .node").length === 2, "new flow starts with two steps");

  // live replay while the rehearsal is still running
  v = await go(w, `#/replay/${run1.run_id}`, 700);
  check(v.querySelector(".replay-head h1").textContent === q, "replay shows the question");
  const liveBadge = v.querySelector(".badge.live");
  console.log("   live badge while running:", Boolean(liveBadge));
  for (let i = 0; i < 60; i++) {
    await sleep(500);
    if (!v.querySelector(".badge.live")) break;
  }
  await sleep(800);
  check(!v.querySelector(".badge.live"), "replay notices the run finished");
  const bubbles = v.querySelectorAll(".bubble-row");
  check(bubbles.length >= 3, "replay shows agent messages: " + bubbles.length);
  check(v.querySelectorAll(".bubble-row.is-thinking").length === 0, "no message still thinking at the end");
  check(v.querySelector(".vote-card"), "vote outcome card shows");
  check(v.querySelector(".final-card .final-rec"), "final decision card shows: " + (v.querySelector(".final-card .final-rec") || {}).textContent);
  check(v.querySelectorAll(".tl-bar").length === bubbles.length, "timeline has a bar per message");
  check(v.querySelector(".rh-outcome .rh-rec"), "header shows the decision");
  check(v.querySelector(".feedback-card .star"), "feedback card shows");

  // playback controls
  const btn = (label) => [...v.querySelectorAll(".replay-controls button")].find((b) => b.textContent === label || b.getAttribute("aria-label") === label);
  btn("Back to the start").click();
  await sleep(100);
  check(v.querySelectorAll(".bubble-row:not(.is-hidden)").length === 0, "rewind hides every message");
  btn("Next message").click();
  await sleep(100);
  check(v.querySelectorAll(".bubble-row:not(.is-hidden)").length >= 1, "step forward reveals a message");
  const cursorAfterStep = Number(v.querySelector(".scrub").value);
  v.querySelector(".replay-controls .play").click();
  await sleep(2500);
  check(Number(v.querySelector(".scrub").value) > cursorAfterStep, "play advances the replay");
  [...v.querySelectorAll(".seg-btn")].find((b) => b.textContent === "Real time").click();
  [...v.querySelectorAll(".seg-btn")].find((b) => b.textContent === "8×").click();
  await sleep(1500);
  if (v.querySelector(".replay-controls .play").textContent === "Pause") v.querySelector(".replay-controls .play").click();
  btn("Jump to the end").click();
  await sleep(100);
  check(v.querySelectorAll(".bubble-row.is-hidden").length === 0, "end shows everything");
  v.querySelectorAll(".bubble-head")[1].click();
  await sleep(200);
  check(v.querySelector(".bubble-row.selected"), "clicking a message selects it");
  const det = v.querySelector(".bubble-row .bubble-more");
  det.open = true; det.dispatchEvent(new w.Event("toggle"));
  await sleep(50);
  check(/Full prompt/.test(det.textContent), "details show the full prompt");
  const saw = v.querySelector(".saw-chip");
  if (saw) { saw.dispatchEvent(new w.MouseEvent("mouseenter")); await sleep(30); check(v.querySelector(".context-glow"), "hovering Saw highlights the source message"); }

  // feedback
  v.querySelectorAll(".star")[3].click();
  [...v.querySelectorAll(".seg-btn")].find((b) => b.textContent === "It was right").click();
  [...v.querySelectorAll(".feedback-card button")].find((b) => b.textContent === "Save").click();
  await sleep(400);
  const saved = await api(`/api/runs/${run1.run_id}`);
  check(saved.feedback.rating === 4 && saved.feedback.outcome_good === true, "feedback saved");

  // a loop flow and a debate flow, to exercise round cards and sides
  for (const f of [loopFlow, debate]) {
    const r = await api("/api/run", { flow: f.raw, question: q, fake: true });
    for (let i = 0; i < 80; i++) { await sleep(500); const s = await api(`/api/runs/${r.run_id}`); if (s.status !== "running") break; }
    v = await go(w, `#/replay/${r.run_id}`, 900);
    check(v.querySelectorAll(".bubble-row").length > 0, `${f.id} replay renders`);
    if (f === loopFlow) check(v.querySelector(".round-card") && v.querySelector(".round-divider"), "loop replay shows rounds");
    if (f === debate) check(v.querySelector(".bubble-row.side-right"), "debate puts the other side on the right");
  }

  // follow a run live from its first event
  const live = await api("/api/run", { flow: loopFlow.raw, question: q, fake: true });
  v = await go(w, `#/replay/${live.run_id}`, 350);
  check(v.querySelector(".badge.live"), "live run shows the Live badge");
  check(v.querySelector(".bubble-row.is-thinking"), "live run shows a thinking message");
  check(v.querySelector(".chip-active"), "live run lights the active agent on the canvas");
  for (let i = 0; i < 80 && v.querySelector(".badge.live"); i++) await sleep(500);
  await sleep(600);
  check(v.querySelector(".final-card") && !v.querySelector(".bubble-row.is-thinking"), "live run ends on the decision");

  v = await go(w, "#/notebook", 800);
  check(v.querySelectorAll(".nb-item").length === 1, "notebook groups runs of one question");
  check(v.querySelector(".chart .dot"), "notebook draws confidence over time");
  const boxes = v.querySelectorAll(".table input[type=checkbox]");
  boxes[0].click(); boxes[1].click();
  [...v.querySelectorAll("button")].find((b) => /Compare/.test(b.textContent)).click();
  await sleep(800);
  check(v.querySelectorAll(".compare-col").length === 2, "compare shows two runs side by side");

  v = await go(w, "#/insights", 800);
  check(v.querySelector(".empty-state"), "insights hides rehearsals by default");
  v.querySelector(".toggle input").click();
  await sleep(600);
  check(v.querySelectorAll(".table").length === 3, "insights tables with rehearsals included");

  console.log(errors.length ? "\nERRORS:\n" + errors.join("\n") : "\nno errors");
  process.exit(errors.length ? 1 : 0);
})().catch((e) => { console.error(e); console.log(errors.join("\n")); process.exit(2); });
