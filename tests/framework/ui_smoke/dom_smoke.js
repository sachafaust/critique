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

// The page's layout helpers (fromRaw/toRaw), whichever name they are exposed under.
const DFw = (w) => w.DF.layout || w.DF;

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
  check(v.querySelector(".ask-hero .composer-hero textarea"), "the box to type a decision sits under the heading");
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

  // the decision: accept it, set a review date, say how it turned out, rate it
  const card = v.querySelector(".decision-card");
  check(card && card.querySelector(".status-badges"), "decision card shows its status");
  card.querySelectorAll(".star")[3].click();
  [...card.querySelectorAll(".seg-btn")].find((b) => b.textContent === "Accept").click();
  [...card.querySelectorAll(".seg-btn")].find((b) => b.textContent === "Right").click();
  const review = card.querySelector("input[type=date]");
  review.value = "2020-01-01";
  card.querySelector("textarea").value = "Fewer billing incidents";
  [...card.querySelectorAll("button")].find((b) => b.textContent === "Save").click();
  await sleep(500);
  const saved = await api(`/api/runs/${run1.run_id}`);
  check(saved.feedback.rating === 4, "rating saved");
  check(saved.decision.status === "accepted" && saved.decision.outcome.result === "right", "decision accepted and outcome recorded");
  check(saved.decision.review_by === "2020-01-01" && saved.decision.expected_outcome === "Fewer billing incidents", "review date and expected outcome saved");
  const trail = await api(`/api/audit?run=${run1.run_id}`);
  check(trail.entries.map((e) => e.action).join(",").includes("decision.updated"), "the audit trail has the change");
  await sleep(200);
  check(v.querySelectorAll(".decision-card .audit-list li").length >= 2, "the replay lists the run's audit trail: " + v.querySelectorAll(".decision-card .audit-list li").length);
  check(v.querySelector(".decision-card a[href$='/otel']"), "the replay offers its OpenTelemetry trace");

  // a loop flow and a debate flow, to exercise round cards and sides
  for (const f of [loopFlow, debate]) {
    const r = await api("/api/run", { flow: f.raw, question: q, fake: true });
    for (let i = 0; i < 80; i++) { await sleep(500); const s = await api(`/api/runs/${r.run_id}`); if (s.status !== "running") break; }
    v = await go(w, `#/replay/${r.run_id}`, 900);
    check(v.querySelectorAll(".bubble-row").length > 0, `${f.id} replay renders`);
    if (f === loopFlow) check(v.querySelector(".round-card") && v.querySelector(".round-divider"), "loop replay shows rounds");
    if (f === debate) check(v.querySelector(".bubble-row.side-right"), "debate puts the other side on the right");
  }

  // a council with blind peer review: rankings, name links, stages, canvas notes
  const council = flows.find((f) => f.id === "council");
  check(council, "council flow ships");
  const cr = await api("/api/run", { flow: council.raw, question: q, fake: true });
  for (let i = 0; i < 80; i++) { await sleep(500); const s = await api(`/api/runs/${cr.run_id}`); if (s.status !== "running") break; }
  v = await go(w, `#/replay/${cr.run_id}`, 1000);
  check(v.querySelector(".ranking-card .tally-row.winner"), "council replay shows the peer ranking card");
  check(v.querySelectorAll(".bubble-row.is-review").length === 3, "three blind reviews show as review bubbles");
  check(v.querySelector(".bubble-row.is-review .rank-chip"), "a review shows how it ranked the answers");
  check(/Read blind/.test(v.querySelector(".bubble-row.is-review .bubble-saw").textContent), "a review says it read blind");
  const mention = v.querySelector(".bubble-row .mention");
  check(mention, "names in a message link to the agent");
  if (mention) { mention.click(); await sleep(100); check(v.querySelector(".bubble-row.flash, .bubble-row.selected"), "a name link jumps to that agent's message"); }
  check(v.querySelector(".flow-svg .chip-note"), "replay canvas notes each member's peer rank");
  const cbtn = (label) => [...v.querySelectorAll(".replay-controls button")].find((b) => b.getAttribute("aria-label") === label);
  cbtn("Back to the start").click();
  let sawTalk = false;
  for (let i = 0; i < 30 && !sawTalk; i++) { cbtn("Next message").click(); await sleep(40); sawTalk = Boolean(v.querySelector(".flow-svg .talk-link")); }
  check(sawTalk, "canvas draws who is reading whom while reviews run");
  cbtn("Jump to the end").click();
  await sleep(100);
  [...v.querySelectorAll(".seg-btn")].find((b) => b.textContent === "Stages").click();
  await sleep(200);
  check(v.querySelector(".conversation.is-hidden") && !v.querySelector(".stages.is-hidden"), "Stages replaces the conversation");
  check(v.querySelectorAll(".stage-card").length === 4, "a stage per step plus the decision: " + v.querySelectorAll(".stage-card").length);
  check(v.querySelectorAll(".stage-card")[0].querySelectorAll(".stage-tab").length === 3, "stage one has a tab per member");
  v.querySelectorAll(".stage-card")[0].querySelectorAll(".stage-tab")[1].click();
  await sleep(100);
  check(v.querySelectorAll(".stage-card")[0].querySelectorAll(".stage-tab")[1].classList.contains("on"), "a tab shows another member's answer");
  check(v.querySelector(".stage-card .ranking-card"), "the review stage carries the ranking");
  [...v.querySelectorAll(".seg-btn")].find((b) => b.textContent === "Side by side").click();
  await sleep(100);
  check(v.querySelectorAll(".stage-card")[0].querySelectorAll(".stage-col").length === 3, "side by side shows every member at once");
  [...v.querySelectorAll(".seg-btn")].find((b) => b.textContent === "Conversation").click();
  await sleep(100);
  check(!v.querySelector(".conversation.is-hidden"), "back to the conversation");

  // an eigenquestion flow draws its 2x2 in the bubbles, the stages and the decision
  const eigen = flows.find((f) => f.id === "eigenquestion-gated");
  check(eigen, "eigenquestion flows ship");
  check(flows.filter((f) => /^eigenquestion-/.test(f.id)).length === 4, "four eigenquestion flows");
  const er = await api("/api/run", { flow: eigen.raw, question: q, fake: true });
  for (let i = 0; i < 80; i++) { await sleep(500); const s = await api(`/api/runs/${er.run_id}`); if (s.status !== "running") break; }
  v = await go(w, `#/replay/${er.run_id}`, 1000);
  const fc = v.querySelector(".final-card .frame-card");
  check(fc, "the decision card draws the frame");
  check(fc && fc.querySelectorAll(".frame-cell").length === 4, "the frame is a 2x2");
  check(fc && fc.querySelector(".frame-cell.is-current .cell-tag.here"), "the 2x2 marks where things stand");
  check(fc && fc.querySelector(".frame-cell.is-target"), "the 2x2 marks where the resolution heads");
  check(fc && fc.querySelector(".frame-res .badge.res"), "the frame names the resolution type");
  check(fc && fc.querySelectorAll(".gate.pass").length === 8, "the frame shows every test passed by the end");
  check(fc && / vs /.test(fc.querySelector(".frame-q").textContent), "the frame names the eigenquestion");
  check(v.querySelector(".bubble-row .frame-card.compact .gate.fail"), "a first-round gatekeeper shows the test it failed");
  check(!/EIGENQUESTION:|QUADRANTS:/.test(v.querySelector(".conversation").textContent), "frame lines are drawn, not printed");
  [...v.querySelectorAll(".seg-btn")].find((b) => b.textContent === "Stages").click();
  await sleep(200);
  check(v.querySelector(".stage-card .stage-panel .frame-card"), "stages show each agent's frame");
  [...v.querySelectorAll(".seg-btn")].find((b) => b.textContent === "Conversation").click();
  await sleep(100);
  const eraw = DFw(w).toRaw(DFw(w).fromRaw(eigen.raw));
  check(eraw.agents.framer.frame === true && !eraw.agents.chair.persona, "the editor keeps the frame setting");

  // a /decision style run: the replay shows the style, the checkpoint and how far the decision can go
  const ftc = flows.find((f) => f.id === "frame-then-council");
  check(ftc, "frame-then-council ships");
  const meta = await api("/api/meta");
  check(meta.styles && meta.styles.some((st) => st.style === "frame-then-council"), "the app lists decision styles");
  const badStyle = await api("/api/run", { flow: ftc.raw, question: q, fake: true, style: "no-such-style" });
  check(badStyle.ok === false, "an unknown style is refused");
  const sr = await api("/api/run", { flow: ftc.raw, question: q, fake: true, style: "frame-then-council" });
  for (let i = 0; i < 80; i++) { await sleep(500); const s = await api(`/api/runs/${sr.run_id}`); if (s.status !== "running") break; }
  v = await go(w, `#/replay/${sr.run_id}`, 1000);
  check([...v.querySelectorAll(".badge")].some((b) => /^Style: frame-then-council/.test(b.textContent)), "the replay names the decision style");
  const cp = v.querySelector(".checkpoint-card");
  check(cp, "the replay shows the checkpoint");
  check(cp && !cp.classList.contains("steered"), "an unattended checkpoint carries on without owner words");
  check(v.querySelector(".final-card .delegation-row"), "the decision says how far it can go without the owner");

  // the editor shows the flow's runs and paints the last one on the canvas
  v = await go(w, "#/flow/council", 1200);
  check(v.querySelector(".editor-actions .run-btn"), "editor puts Run first");
  check(v.querySelector(".runs-strip .run-card[href^='#/replay/']"), "editor lists runs with a replay link");
  check(v.querySelector(".editor .flow-svg .chip-note"), "editor canvas shows the last run's figures");
  check(v.querySelector(".editor .flow-svg .node-foot"), "editor canvas says what each step reads");

  // the Runs page lists every run
  v = await go(w, "#/runs", 800);
  check(v.querySelectorAll(".run-row").length >= 4, "runs page lists runs: " + v.querySelectorAll(".run-row").length);
  check(v.querySelector(".run-row").getAttribute("href").startsWith("#/replay/"), "a run opens its replay");

  // the Sessions dashboard groups runs by where they came from
  v = await go(w, "#/sessions", 800);
  v.querySelector(".runs-filters .toggle input").click();
  await sleep(300);
  check(v.querySelectorAll(".sess-card").length >= 1, "sessions page shows session cards: " + v.querySelectorAll(".sess-card").length);
  check(v.querySelector(".sess-card .harness-mark.h-app"), "app runs are marked as the app's");
  check(v.querySelector(".sess-card .status-stack .stack-part.accepted"), "the status bar shows the accepted decision");
  check(v.querySelectorAll(".sess-tile").length === 6, "sessions page has its summary tiles");
  check(v.querySelector(".sess-due .run-row[href='#/replay/" + run1.run_id + "']") === null, "a decision with an outcome is not due for review");
  check(v.querySelector(".sess-activity .audit-list li"), "recent changes come from the audit log");
  check(v.querySelector("a[href='/api/export']"), "a backup download is offered");
  [...v.querySelectorAll("button")].find((b) => b.textContent === "Check the audit log").click();
  await sleep(500);
  check(/Audit log intact/.test(v.textContent), "the audit check passes");
  const sel = v.querySelector("select[aria-label='Decision status']");
  sel.value = "accepted"; sel.dispatchEvent(new w.Event("change"));
  await sleep(100);
  check(v.querySelectorAll(".sess-card .run-row").length === 1, "filtering by status leaves the accepted decision");
  const zip = await fetch(new URL("/api/export", BASE));
  const zipBytes = new Uint8Array(await zip.arrayBuffer());
  check(zip.ok && zip.headers.get("content-type") === "application/zip" && zipBytes[0] === 0x50 && zipBytes[1] === 0x4b, "the backup downloads as a zip");

  // follow a run live from its first event
  const live = await api("/api/run", { flow: loopFlow.raw, question: q, fake: true });
  v = await go(w, `#/replay/${live.run_id}`, 350);
  check(v.querySelector(".badge.live"), "live run shows the Live badge");
  check(v.querySelector(".bubble-row.is-thinking"), "live run shows a thinking message");
  check(v.querySelector(".chip-active"), "live run lights the active agent on the canvas");
  for (let i = 0; i < 80 && v.querySelector(".badge.live"); i++) await sleep(500);
  await sleep(600);
  check(v.querySelector(".final-card") && !v.querySelector(".bubble-row.is-thinking"), "live run ends on the decision");

  // back on Ask, recent decisions are readable cards that open their replay
  v = await go(w, "#/ask", 600);
  const fresh = [...v.querySelectorAll("button")].find((b) => b.textContent === "Start a new question");
  if (fresh) { fresh.click(); await sleep(600); }
  check(v.querySelector(".ask-hero .composer-hero textarea") && !v.querySelector(".ask > .composer"), "a new question starts from the box under the heading");
  const cards = v.querySelectorAll(".recent-card");
  check(cards.length >= 1, "recent decisions show as cards: " + cards.length);
  check(cards[0] && cards[0].querySelector(".recent-a-text").textContent.trim(), "each card shows the answer it came to");
  check(cards[0] && /^#\/replay\/run_/.test(cards[0].querySelector(".recent-actions a.btn").getAttribute("href")), "each card opens the replay");
  check(cards[0] && cards[0].querySelector(".recent-q").getAttribute("href") === cards[0].querySelector(".recent-actions a.btn").getAttribute("href"), "the question links to the replay too");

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
  check(v.querySelectorAll(".table").length === 4, "insights tables with rehearsals included: " + v.querySelectorAll(".table").length);
  check(/Decision styles/.test(v.textContent), "insights compares decision styles");

  console.log(errors.length ? "\nERRORS:\n" + errors.join("\n") : "\nno errors");
  process.exit(errors.length ? 1 : 0);
})().catch((e) => { console.error(e); console.log(errors.join("\n")); process.exit(2); });
