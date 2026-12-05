/* Decision replay: the whole run as a conversation, on the flow canvas and on a timeline.
 *
 * Everything is derived from the run's event log, so the same view plays a saved run and
 * follows a live one. A cursor (how many events have "happened") drives every pane:
 * the canvas lights steps and agents, the timeline moves its playhead, and the conversation
 * reveals each agent's message, what it saw and what it concluded. */
"use strict";

(function () {
  const DF = window.DF;
  const { el } = DF;

  DF.views = DF.views || {};

  // Turn-by-turn pacing at 1×, in ms per event.
  const PACE = {
    run_started: 300, step_started: 260, step_completed: 120, agent_started: 380,
    agent_completed: 1000, agent_error: 700, vote_tallied: 900, iteration_started: 320,
    iteration_completed: 800, budget_exceeded: 800, run_completed: 700,
  };
  // Events the step buttons stop on.
  const STOPS = new Set(["agent_completed", "agent_error", "vote_tallied", "iteration_completed", "budget_exceeded", "run_completed"]);
  const SPEEDS = [1, 2, 4, 8];

  function stepLabel(path) {
    const nums = [...String(path || "").matchAll(/\[(\d+)\]/g)].map((m) => Number(m[1]) + 1);
    return nums.length ? "Step " + nums.join(".") : "Step";
  }

  function isTopLevel(path) { return /^steps\[\d+\]$/.test(path || ""); }

  function fmtTally(v) { return Number.isInteger(v) ? String(v) : Number(v).toFixed(2); }

  function sameRec(a, b) {
    return a && b && a.trim().toLowerCase() === b.trim().toLowerCase();
  }

  DF.views.replay = async function replay(root, params) {
    await DF.loadMeta();
    const runId = params.id;
    let first;
    try {
      first = await DF.api(`/api/runs/${encodeURIComponent(runId)}`);
    } catch (e) {
      root.append(el("div", { class: "page empty-state" },
        el("h1", { text: "This run isn't here" }),
        el("p", { class: "muted", text: "It may have been deleted, or it ran before history was kept." }),
        DF.button("Back to the notebook", () => DF.go("#/notebook"), "primary")));
      return;
    }

    // ── state ──────────────────────────────────────────────────────────────────
    const S = {
      status: first.status,
      error: first.error,
      record: first.record,
      rawFlow: first.flow || null,
      flow: null,
      question: first.question || (first.record && first.record.question) || "",
      feedback: first.feedback || {},
      rehearsal: Boolean(first.rehearsal),
      saved: Boolean(first.saved),
      events: [],
      cursor: 0,
      clock: 0,
      acc: 0,
      playing: false,
      speed: 1,
      mode: "order", // order | time
      follow: first.status === "running",
      selectedCall: null,
      view: {},
    };
    try { S.flow = S.rawFlow ? DF.fromRaw(S.rawFlow) : null; } catch (e) { S.flow = null; }
    const colors = DF.agentColors(S.flow ? Object.keys(S.flow.agents) : []);
    const hueOf = (agent) => {
      if (colors[agent] === undefined) colors[agent] = DF.HUES[Object.keys(colors).length % DF.HUES.length];
      return colors[agent];
    };

    // Model built from events: conversation items, calls by index, lanes for the timeline.
    const M = { items: [], calls: new Map(), stepItems: new Map(), lanes: [], bands: [], openBands: new Map(), stops: [] };

    // ── layout ─────────────────────────────────────────────────────────────────
    const head = el("header", { class: "replay-head" });
    const canvasBox = el("section", { class: "replay-canvas", "aria-label": "Flow" });
    const timelineBox = el("section", { class: "replay-timeline", "aria-label": "Timeline" });
    const controls = el("div", { class: "replay-controls", role: "toolbar", "aria-label": "Replay controls" });
    const conv = el("section", { class: "conversation", "aria-label": "Conversation", "aria-live": "polite" });
    const convWrap = el("div", { class: "conversation-col" },
      el("div", { class: "conv-head" },
        el("h2", { text: "Conversation" }),
        el("span", { class: "muted small", text: "Click a message to jump there. Hover “Saw” to see the context it had." })),
      conv);
    root.append(el("div", { class: "replay" },
      head,
      el("div", { class: "replay-body" },
        el("div", { class: "replay-left" }, canvasBox, controls, timelineBox),
        convWrap)));

    // ── header ─────────────────────────────────────────────────────────────────
    function drawHead() {
      DF.clear(head);
      const r = S.record;
      const flowName = (S.rawFlow && (S.rawFlow.name || S.rawFlow.id)) || (r && r.flow_id) || "flow";
      const started = r && r.started_at;
      const eyebrow = el("div", { class: "eyebrow" },
        el("a", { href: "#/notebook", text: "Notebook" }), " › ",
        el("span", { text: flowName }),
        started ? el("span", { class: "muted", text: " · " + DF.dateTime(started) }) : null,
        S.rehearsal ? DF.badge("Rehearsal · offline answers, no cost", "muted") : null,
        r && r.mode === "host" ? DF.badge("Host mode · one model played every agent", "muted") : null,
        S.status === "running" ? DF.badge("Live", "live") : null);
      const q = el("div", { class: "rh-question" }, eyebrow, el("h1", { text: S.question }));

      let outcome;
      if (S.status === "running") {
        outcome = el("div", { class: "rh-outcome pending" },
          el("span", { class: "spinner", "aria-hidden": "true" }),
          el("div", {}, el("div", { class: "eyebrow", text: "Deciding" }),
            el("strong", { text: "The agents are still talking" })));
      } else if (S.status === "error") {
        outcome = el("div", { class: "rh-outcome failed" },
          el("div", {}, el("div", { class: "eyebrow", text: "Run failed" }),
            el("strong", { text: S.error || "The run stopped with an error" })));
      } else if (r) {
        const dissent = (r.dissent || []).map((p) => p.agent);
        outcome = el("div", { class: "rh-outcome" },
          DF.confidenceRing(r.confidence, 64),
          el("div", {},
            el("div", { class: "eyebrow", text: "Decision" }),
            el("strong", { class: "rh-rec", text: r.recommendation || "No clear recommendation" }),
            el("div", { class: "muted small" },
              r.decided_by ? `Decided by ${r.decided_by}` : "",
              dissent.length ? ` · dissent from ${dissent.join(", ")}` : " · no dissent",
              r.stop_reason && r.stop_reason !== "completed" ? ` · ${r.stop_reason}` : "")));
      }

      const stat = (label, value, cls) => el("div", { class: "stat " + (cls || "") },
        el("span", { class: "stat-value", text: value }), el("span", { class: "stat-label", text: label }));
      const stats = el("div", { class: "rh-stats" },
        r ? [
          stat("calls", String(r.calls)),
          stat(S.rehearsal ? "cost (rehearsal)" : "cost", DF.money(r.cost_usd, 3) + (r.cost_complete ? "" : "+")),
          stat("time", DF.duration(r.duration_ms)),
          stat("errors", String(r.errors), r.errors ? "bad" : ""),
          r.iterations ? stat("rounds", String(r.iterations)) : null,
        ] : stat("calls so far", String(M.calls.size)));

      const flowKnown = S.rawFlow && DF.state.meta.flows.some((f) => f.id === S.rawFlow.id);
      const actions = el("div", { class: "rh-actions" },
        S.rawFlow ? DF.button("Ask again", () => DF.openRunDialog(S.rawFlow, S.question), "primary small") : null,
        S.rawFlow ? DF.button("Open flow", () => {
          if (flowKnown) DF.go(`#/flow/${encodeURIComponent(S.rawFlow.id)}`);
          else { DF.scratch.draftFlow = S.rawFlow; DF.go("#/flow/draft"); }
        }, "small") : null,
        S.saved && S.status !== "running" ? DF.button("Delete", confirmDelete, "small ghost danger") : null);
      head.append(q, outcome, stats, actions);
    }

    function confirmDelete() {
      DF.modal("Delete this run?", el("div", { class: "modal-body" },
        el("p", { text: "The replay and its feedback are removed from your history. This can't be undone." })),
      (close) => [
        DF.button("Keep it", close, "ghost"),
        DF.button("Delete run", async () => {
          await DF.api(`/api/runs/${runId}/delete`, {});
          close();
          DF.toast("Run deleted");
          DF.go("#/notebook");
        }, "danger"),
      ]);
    }

    // ── conversation items ─────────────────────────────────────────────────────
    function addItem(item) {
      M.items.push(item);
      conv.append(item.node);
      return item;
    }

    function questionItem() {
      return addItem({
        kind: "question", start: -1,
        node: el("div", { class: "msg-user" },
          el("div", { class: "bubble user" },
            el("div", { class: "bubble-head" }, el("strong", { text: "You asked" })),
            el("div", { class: "bubble-body" }, DF.markdown(S.question)))),
      });
    }

    function stepItem(idx, d) {
      const step = S.flow ? DF.findStep(S.flow.steps, d.step) : null;
      const title = step ? DF.stepTitle(step.type) : DF.titleCase(d.primitive);
      const desc = step ? DF.describeStep(step) : "";
      const loop = d.primitive === "iterate_until";
      const node = el("div", { class: "step-divider" + (isTopLevel(d.step) ? "" : " nested") + (loop ? " loop" : ""), "data-path": d.step },
        el("span", { class: "step-num", text: stepLabel(d.step) }),
        el("span", { class: "step-title", text: loop ? "Loop · " + (step ? DF.untilText(step.args) : "") : title }),
        desc && !loop ? el("span", { class: "step-desc muted", text: desc }) : null);
      const item = addItem({ kind: "step", start: idx, path: d.step, node });
      if (!M.stepItems.has(d.step)) M.stepItems.set(d.step, item);
      return item;
    }

    function roundItem(idx, d) {
      return addItem({
        kind: "round", start: idx, path: d.step,
        node: el("div", { class: "round-divider" }, el("span", { text: `Round ${d.iteration}` })),
      });
    }

    function sideFor(stepPath, agent) {
      const step = S.flow ? DF.findStep(S.flow.steps, stepPath) : null;
      if (!step || step.type !== "debate_judge") return "left";
      if ((step.args.against || []).includes(agent)) return "right";
      if (step.args.judge === agent) return "center";
      return "left";
    }

    function callItem(idx, e) {
      const d = e.data;
      const agentSpec = S.flow && S.flow.agents[d.agent];
      const persona = d.persona || (agentSpec && agentSpec.persona);
      const hue = hueOf(d.agent);
      const side = sideFor(d.step, d.agent);
      const timeEl = el("span", { class: "bubble-time" });
      const body = el("div", { class: "bubble-body" },
        el("span", { class: "typing", "aria-label": "thinking" }, el("i"), el("i"), el("i")));
      const outcome = el("div", { class: "bubble-outcome" });
      const saw = el("div", { class: "bubble-saw" });
      const more = el("details", { class: "bubble-more" }, el("summary", { text: "What it was asked" }));
      const item = {
        kind: "call", start: idx, end: undefined, ci: d.call_index, agent: d.agent, step: d.step,
        iteration: d.iteration, startData: d, endData: null, error: null, t0: e.t_ms || 0, t1: null,
      };
      const headEl = el("button", {
        type: "button", class: "bubble-head",
        "aria-label": `${d.agent}: jump the replay to this message`,
        onClick: () => selectCall(item, true),
      },
        DF.avatar(d.agent, hue),
        el("span", { class: "who" },
          el("strong", { text: d.agent }),
          el("span", { class: "muted small", text: [persona ? DF.personaName(persona) : "", DF.modelLabel(d.model)].filter(Boolean).join(" · ") })),
        timeEl);
      const ctx = d.context_from || [];
      saw.append(el("span", { class: "saw-label", text: "Saw" }));
      if (!ctx.length) saw.append(el("span", { class: "muted small", text: "only the question" }));
      for (const name of ctx) {
        const chip = el("button", {
          type: "button", class: "saw-chip", style: DF.hueStyle(hueOf(name)),
          onMouseenter: () => highlightContext(item, name, true),
          onMouseleave: () => highlightContext(item, name, false),
          onFocus: () => highlightContext(item, name, true),
          onBlur: () => highlightContext(item, name, false),
          onClick: () => { const src = contextSource(item, name); if (src) scrollToItem(src, true); },
        }, name);
        saw.append(chip);
      }
      more.addEventListener("toggle", () => { if (more.open) fillDetails(item, more); });
      item.node = el("article", {
        class: `bubble-row side-${side}`, "data-ci": String(d.call_index), style: DF.hueStyle(hue),
      }, el("div", { class: "bubble" }, headEl, saw, body, outcome, more));
      item.parts = { timeEl, body, outcome, more };
      M.calls.set(d.call_index, item);
      lane(d.agent).calls.push(item);
      addItem(item);
      renderCallTime(item);
      return item;
    }

    function finishCall(idx, e, ok) {
      const d = e.data;
      const item = M.calls.get(d.call_index);
      if (!item) return;
      item.end = idx;
      item.t1 = e.t_ms || item.t0;
      item.endData = d;
      const { body, outcome } = item.parts;
      DF.clear(body);
      DF.clear(outcome);
      if (!ok) {
        item.error = d.error || "The call failed";
        item.node.classList.add("is-error");
        body.append(el("p", { class: "error-text", text: item.error }));
      } else {
        body.append(DF.markdown(DF.stripStructured(d.text || "")));
        if (d.recommendation) outcome.append(el("span", { class: "rec-pill", title: "Recommendation", text: d.recommendation }));
        if (d.confidence !== null && d.confidence !== undefined) {
          outcome.append(el("span", { class: "conf", title: "Confidence" }, DF.bar(d.confidence), el("span", { text: DF.pct(d.confidence) })));
        }
        if (d.vote) outcome.append(DF.badge("votes " + d.vote, "vote"));
        if (d.score !== null && d.score !== undefined) outcome.append(DF.badge("score " + DF.pct(d.score), "muted"));
        if (d.route === "claude_code") outcome.append(DF.badge("via your Claude Code login", "muted"));
        if (d.route === "codex") outcome.append(DF.badge("via your Codex login", "muted"));
        if (!d.recommendation && d.confidence === null) outcome.append(DF.badge("no structured answer", "warn"));
      }
      renderCallTime(item);
      markAgreement(item);
    }

    function renderCallTime(item) {
      const at = "+" + DF.duration(item.t0);
      const took = item.endData && item.endData.duration_ms ? " · took " + DF.duration(item.endData.duration_ms) : "";
      const cost = item.endData && item.endData.cost_usd ? " · " + DF.money(item.endData.cost_usd, 4) : "";
      item.parts.timeEl.textContent = at + took + (S.rehearsal ? "" : cost);
    }

    function markAgreement(item) {
      const final = S.record && S.record.recommendation;
      const mine = item.endData && (item.endData.vote || item.endData.recommendation);
      item.node.classList.toggle("agrees", Boolean(final && sameRec(final, mine)));
    }

    function fillDetails(item, more) {
      const c = S.record && (S.record.contributions || []).find((x) => x.call_index === item.ci);
      const d = item.startData;
      DF.clear(more);
      more.append(el("summary", { text: "What it was asked" }));
      const rows = el("dl", { class: "ask-detail" });
      const row = (k, v) => { if (v) rows.append(el("dt", { text: k }), el("dd", {}, v)); };
      row("Step", `${stepLabel(item.step)}${item.iteration ? " · round " + item.iteration : ""}`);
      row("Instruction", d.instruction || (c && c.instruction));
      row("Context", (d.context_from || []).length ? (d.context_from || []).join(", ") : "Only the question");
      if (c && c.options && c.options.length) row("Options", c.options.join(" · "));
      if (c && c.role) row("Role", c.role);
      if (item.endData && item.endData.input_tokens) {
        row("Tokens", `${item.endData.input_tokens} in · ${item.endData.output_tokens} out`);
      }
      more.append(rows);
      if (c && c.prompt) {
        more.append(el("details", { class: "prompt-detail" }, el("summary", { text: "Full prompt" }), el("pre", { text: c.prompt })));
        if (c.system_prompt) more.append(el("details", { class: "prompt-detail" }, el("summary", { text: "System prompt (persona)" }), el("pre", { text: c.system_prompt })));
      } else {
        more.append(el("p", { class: "muted small", text: "The full prompt appears here once the run has finished." }));
      }
    }

    function voteItem(idx, d) {
      const total = Object.values(d.tally || {}).reduce((a, b) => a + b, 0) || 1;
      const rows = Object.entries(d.tally || {}).sort((a, b) => b[1] - a[1]).map(([opt, n]) =>
        el("div", { class: "tally-row" + (opt === d.winner ? " winner" : "") },
          el("span", { class: "tally-opt", text: opt }),
          DF.bar(n / total, opt === d.winner ? "win" : ""),
          el("span", { class: "tally-n", text: fmtTally(n) })));
      const voters = Object.entries(d.votes || {}).map(([agent, v]) =>
        el("span", { class: "voter", style: DF.hueStyle(hueOf(agent)) }, DF.avatar(agent, hueOf(agent), "xs"), `${agent}: ${v || "no vote"}`));
      return addItem({
        kind: "vote", start: idx, path: d.step,
        node: el("div", { class: "outcome-card vote-card" },
          el("div", { class: "oc-head" }, el("span", { class: "oc-kind", text: `${stepLabel(d.step)} · ${(d.method || "majority").replace("_", " ")} vote` }),
            el("strong", { text: d.winner ? `${d.winner} wins` : "No winner" }),
            d.tie ? DF.badge(d.tie_broken_by ? `tie broken by ${d.tie_broken_by}` : "tie", "warn") : null),
          el("div", { class: "tally" }, rows),
          voters.length ? el("div", { class: "voters" }, voters) : null),
      });
    }

    function roundResultItem(idx, d) {
      const measured = d.measured === null || d.measured === undefined ? null : d.measured;
      return addItem({
        kind: "roundResult", start: idx, path: d.step,
        node: el("div", { class: "outcome-card round-card" + (d.met ? " met" : "") },
          el("div", { class: "oc-head" },
            el("span", { class: "oc-kind", text: `Round ${d.iteration} result` }),
            el("strong", { text: d.met ? "Threshold met, loop ends" : "Not there yet, going again" })),
          el("div", { class: "threshold" },
            el("span", { class: "bar-wrap" }, DF.bar(measured, d.met ? "win" : ""),
              el("span", { class: "threshold-mark", style: { left: (Math.max(0, Math.min(1, d.threshold)) * 100).toFixed(1) + "%" } })),
            el("span", { class: "small", text: `${measured === null ? "nothing measured" : DF.pct(measured)} vs ${DF.pct(d.threshold)} needed` }))),
      });
    }

    function budgetItem(idx, d) {
      return addItem({
        kind: "budget", start: idx,
        node: el("div", { class: "outcome-card warn-card" },
          el("div", { class: "oc-head" }, el("span", { class: "oc-kind", text: "Budget" }), el("strong", { text: "Stopped by the budget cap" })),
          el("p", { class: "small", text: d.reason || "" })),
      });
    }

    function finalItem(idx, d) {
      const item = addItem({ kind: "final", start: idx, node: el("div", { class: "outcome-card final-card" }), data: d });
      drawFinal(item);
      return item;
    }

    function drawFinal(item) {
      const r = S.record;
      const d = item.data || {};
      const node = item.node;
      DF.clear(node);
      const rec = (r && r.recommendation) || d.recommendation;
      const conf = r ? r.confidence : d.confidence;
      node.append(el("div", { class: "oc-head" },
        el("span", { class: "oc-kind", text: "Decision" }),
        el("strong", { class: "final-rec", text: rec || "No clear recommendation" })));
      node.append(el("div", { class: "final-row" }, DF.confidenceRing(conf, 52),
        el("div", { class: "small" },
          r && r.decided_by ? el("div", {}, "Decided by ", el("strong", { text: r.decided_by })) : null,
          el("div", { class: "muted", text: (r ? r.stop_reason : d.stop_reason) === "completed" ? "Completed every step" : (r ? r.stop_reason : d.stop_reason) || "" }))));
      if (r && r.rationale) {
        node.append(el("details", { class: "rationale" }, el("summary", { text: "Rationale" }), DF.markdown(DF.stripStructured(r.rationale))));
      }
      if (r && (r.positions || []).length) {
        const list = el("div", { class: "positions" });
        for (const p of r.positions) {
          const dissent = (r.dissent || []).some((x) => x.agent === p.agent);
          list.append(el("div", { class: "position" + (dissent ? " dissent" : "") },
            DF.avatar(p.agent, hueOf(p.agent), "xs"),
            el("span", { class: "pos-agent", text: p.agent }),
            el("span", { class: "pos-rec", text: p.recommendation || "–" }),
            el("span", { class: "pos-conf muted", text: DF.pct(p.confidence) }),
            dissent ? DF.badge("dissent", "warn") : null));
        }
        node.append(el("div", { class: "eyebrow", text: "Where everyone landed" }), list);
      }
    }

    // ── feedback: how did it turn out? ─────────────────────────────────────────
    const feedbackBox = el("div", { class: "feedback-card" });
    function drawFeedback() {
      DF.clear(feedbackBox);
      if (S.status === "running") return;
      const fb = S.feedback || {};
      let rating = fb.rating || 0;
      let good = fb.outcome_good;
      const stars = el("div", { class: "stars", role: "radiogroup", "aria-label": "Rate this decision" });
      const drawStars = () => {
        DF.clear(stars);
        for (let i = 1; i <= 5; i++) {
          stars.append(el("button", {
            type: "button", class: "star" + (i <= rating ? " on" : ""), role: "radio",
            "aria-checked": i === rating ? "true" : "false", "aria-label": `${i} star${i > 1 ? "s" : ""}`,
            onClick: () => { rating = i; drawStars(); },
          }, "★"));
        }
      };
      drawStars();
      const goodBtns = el("div", { class: "seg", role: "group", "aria-label": "Was the decision right?" });
      const drawGood = () => {
        DF.clear(goodBtns);
        [[true, "It was right"], [false, "It was wrong"]].forEach(([v, label]) => {
          goodBtns.append(el("button", {
            type: "button", class: "seg-btn" + (good === v ? " on" : ""), "aria-pressed": good === v ? "true" : "false",
            onClick: () => { good = good === v ? undefined : v; drawGood(); },
          }, label));
        });
      };
      drawGood();
      const note = el("textarea", { rows: 2, class: "wide", placeholder: "What happened next? (kept with this run)", "aria-label": "Outcome note", value: fb.note || "" });
      const save = DF.button("Save", async () => {
        if (!S.saved) { DF.toast("This run wasn't saved to history, so feedback can't be kept", "warn"); return; }
        const body = { note: note.value };
        if (rating) body.rating = rating;
        if (good !== undefined) body.outcome_good = good;
        try {
          const res = await DF.api(`/api/runs/${runId}/feedback`, body);
          S.feedback = res.feedback || body;
          DF.toast("Saved. It counts in Insights.");
        } catch (e) { DF.toast("Couldn't save: " + e.message, "bad"); }
      }, "primary small");
      feedbackBox.append(
        el("div", { class: "eyebrow", text: "How did it turn out?" }),
        el("div", { class: "fb-row" }, stars, goodBtns),
        note,
        el("div", { class: "fb-row end" },
          fb.updated_at ? el("span", { class: "muted small", text: "Last saved " + DF.when(fb.updated_at) }) : null, save));
    }

    // ── ingest events (initial load and live polling) ──────────────────────────
    function lane(agent) {
      let l = M.lanes.find((x) => x.agent === agent);
      if (!l) { l = { agent, calls: [] }; M.lanes.push(l); }
      return l;
    }

    function ingest(events) {
      for (const e of events) {
        const idx = S.events.length;
        S.events.push(e);
        const d = e.data || {};
        switch (e.type) {
          case "step_started":
            stepItem(idx, d);
            if (isTopLevel(d.step)) M.openBands.set(d.step, M.bands.push({ path: d.step, primitive: d.primitive, start: idx, t0: e.t_ms || 0 }) - 1);
            break;
          case "step_completed": {
            const b = M.openBands.get(d.step);
            if (b !== undefined) { M.bands[b].end = idx; M.bands[b].t1 = e.t_ms || 0; M.openBands.delete(d.step); }
            break;
          }
          case "iteration_started": roundItem(idx, d); break;
          case "agent_started": callItem(idx, e); break;
          case "agent_completed": finishCall(idx, e, true); break;
          case "agent_error": finishCall(idx, e, false); break;
          case "vote_tallied": voteItem(idx, d); break;
          case "iteration_completed": roundResultItem(idx, d); break;
          case "budget_exceeded": budgetItem(idx, d); break;
          case "run_completed": finalItem(idx, d); break;
          default: break;
        }
        if (STOPS.has(e.type)) M.stops.push(idx + 1);
      }
      // keep the feedback card last
      conv.append(feedbackBox);
    }

    // ── canvas ─────────────────────────────────────────────────────────────────
    let vp = null;
    function stateAt(c) {
      const states = {};
      const loopRounds = {};
      const tallies = {};
      const activeChips = new Set();
      const doneChips = new Set();
      const ioState = {};
      let decision = "";
      for (let i = 0; i < c && i < S.events.length; i++) {
        const e = S.events[i];
        const d = e.data || {};
        switch (e.type) {
          case "run_started": ioState.question = "active"; break;
          case "step_started": states[d.step] = "active"; ioState.question = "done"; break;
          case "step_completed": if (states[d.step] !== "error") states[d.step] = "done"; break;
          case "agent_started": activeChips.add(`${d.step}|${d.agent}`); break;
          case "agent_completed": activeChips.delete(`${d.step}|${d.agent}`); doneChips.add(`${d.step}|${d.agent}`); break;
          case "agent_error": activeChips.delete(`${d.step}|${d.agent}`); states[d.step] = "error"; break;
          case "iteration_started": loopRounds[d.step] = `round ${d.iteration}`; break;
          case "iteration_completed":
            loopRounds[d.step] = `round ${d.iteration} · ${d.measured === null || d.measured === undefined ? "–" : DF.pct(d.measured)}/${DF.pct(d.threshold)}${d.met ? " ✓" : ""}`;
            break;
          case "vote_tallied":
            tallies[d.step] = Object.entries(d.tally || {}).map(([k, v]) => `${k} ${fmtTally(v)}`).join(" · ");
            break;
          case "run_completed": ioState.decision = "done"; decision = d.recommendation || ""; break;
          default: break;
        }
      }
      return { states, loopRounds, tallies, activeChips, doneChips, ioState, decision };
    }

    function drawCanvas() {
      if (!S.flow) {
        if (!canvasBox.firstChild) canvasBox.append(el("p", { class: "muted pad", text: "This run has no saved flow to draw." }));
        return;
      }
      const st = stateAt(S.cursor);
      const rendered = DF.renderCanvas(S.flow, {
        colors,
        states: st.states, loopRounds: st.loopRounds, tallies: st.tallies,
        activeChips: st.activeChips, doneChips: st.doneChips,
        ioState: st.ioState, question: S.question, decision: st.decision,
        selected: S.selectedCall ? S.selectedCall.step : null,
        onSelect: (path) => { if (path) jumpToStep(path); },
      });
      if (!vp) {
        vp = DF.canvasViewport(rendered, S.view);
        canvasBox.append(vp.frame);
      } else {
        vp.frame.querySelector(".canvas-stage").replaceChildren(rendered.svg);
      }
    }

    // ── timeline: one lane per agent, one bar per call ─────────────────────────
    const tl = { lanes: el("div", { class: "tl-lanes" }), heads: [], bars: [], axis: el("div", { class: "tl-axis" }) };
    timelineBox.append(tl.axis, tl.lanes);

    function total() {
      if (S.mode === "time") {
        const last = S.events.length ? S.events[S.events.length - 1].t_ms || 0 : 0;
        return Math.max(1, last, (S.record && S.record.duration_ms) || 0);
      }
      return Math.max(1, S.events.length);
    }
    function xOf(idx, t) {
      return S.mode === "time" ? (t || 0) / total() : idx / total();
    }
    const pctStyle = (v) => (Math.max(0, Math.min(1, v)) * 100).toFixed(2) + "%";

    function drawTimeline() {
      DF.clear(tl.lanes);
      DF.clear(tl.axis);
      tl.heads = [];
      tl.bars = [];
      // Step bands across the top.
      const bandTrack = el("div", { class: "tl-track band-track" });
      for (const b of M.bands) {
        const x0 = xOf(b.start, b.t0);
        const x1 = b.end === undefined ? 1 : xOf(b.end + 1, b.t1);
        const step = S.flow ? DF.findStep(S.flow.steps, b.path) : null;
        const label = step ? `${stepLabel(b.path)} · ${DF.stepTitle(step.type)}` : stepLabel(b.path);
        bandTrack.append(el("button", {
          type: "button", class: `tl-band prim-${b.primitive}`, title: label, "aria-label": label,
          style: { left: pctStyle(x0), width: pctStyle(Math.max(0.004, x1 - x0)) },
          onClick: (ev) => { ev.stopPropagation(); jumpToStep(b.path); },
        }, stepLabel(b.path).replace("Step ", "")));
      }
      const bandHead = el("span", { class: "tl-head" });
      bandTrack.append(bandHead);
      tl.heads.push(bandHead);
      tl.axis.append(el("span", { class: "tl-name muted small", text: "Steps" }), bandTrack);
      bandTrack.addEventListener("click", (ev) => seekFromTrack(ev, bandTrack));

      for (const l of M.lanes) {
        const track = el("div", { class: "tl-track" });
        for (const item of l.calls) {
          const x0 = xOf(item.start, item.t0);
          const x1 = item.end === undefined ? xOf(S.events.length, total()) : xOf(item.end + 1, item.t1);
          const rec = item.endData && (item.endData.vote || item.endData.recommendation);
          const title = `${item.agent} · ${stepLabel(item.step)}${item.iteration ? " round " + item.iteration : ""}${rec ? " · " + rec : ""}${item.error ? " · failed" : ""}`;
          const bar = el("button", {
            type: "button", class: "tl-bar", title, "aria-label": title,
            style: Object.assign({ left: pctStyle(x0), width: pctStyle(Math.max(0.006, x1 - x0)) }, DF.hueStyle(hueOf(item.agent))),
            onClick: (ev) => { ev.stopPropagation(); selectCall(item, true); },
          });
          bar._item = item;
          tl.bars.push(bar);
          track.append(bar);
        }
        const h = el("span", { class: "tl-head" });
        track.append(h);
        tl.heads.push(h);
        track.addEventListener("click", (ev) => seekFromTrack(ev, track));
        const spec = S.flow && S.flow.agents[l.agent];
        tl.lanes.append(el("div", { class: "tl-lane" },
          el("span", { class: "tl-name", title: spec && spec.role ? spec.role : l.agent },
            DF.avatar(l.agent, hueOf(l.agent), "xs"), el("span", { text: l.agent })),
          track));
      }
      syncTimeline();
    }

    function syncTimeline() {
      const pos = S.mode === "time" ? S.clock / total() : S.cursor / total();
      for (const h of tl.heads) h.style.left = pctStyle(pos);
      for (const bar of tl.bars) {
        const it = bar._item;
        bar.classList.toggle("future", it.start >= S.cursor);
        bar.classList.toggle("running", it.start < S.cursor && (it.end === undefined || it.end >= S.cursor));
        bar.classList.toggle("error", Boolean(it.error) && it.end !== undefined && it.end < S.cursor);
        bar.classList.toggle("selected", S.selectedCall === it);
      }
    }

    function seekFromTrack(ev, track) {
      const rect = track.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (ev.clientX - rect.left) / (rect.width || 1)));
      pause();
      S.follow = false;
      if (S.mode === "time") seekClock(frac * total());
      else seek(Math.round(frac * S.events.length));
    }

    // ── controls ───────────────────────────────────────────────────────────────
    const range = el("input", { type: "range", class: "scrub", min: 0, max: 0, value: 0, "aria-label": "Replay position",
      onInput: (e) => { pause(); S.follow = false; seek(Number(e.target.value)); } });
    const playBtn = DF.button("Play", () => togglePlay(), "primary small play");
    const posLabel = el("span", { class: "pos-label small muted", "aria-live": "off" });
    const liveBtn = DF.button("Jump to live", () => { S.follow = true; seek(S.events.length); drawControls(); }, "small ghost");
    const speedSeg = el("div", { class: "seg", role: "group", "aria-label": "Speed" });
    const modeSeg = el("div", { class: "seg", role: "group", "aria-label": "Timing" });

    function drawControls() {
      DF.clear(controls);
      DF.clear(speedSeg);
      DF.clear(modeSeg);
      for (const s of SPEEDS) {
        speedSeg.append(el("button", { type: "button", class: "seg-btn" + (S.speed === s ? " on" : ""), "aria-pressed": S.speed === s ? "true" : "false",
          onClick: () => { S.speed = s; drawControls(); } }, s + "×"));
      }
      [["order", "Turn by turn"], ["time", "Real time"]].forEach(([m, label]) => {
        modeSeg.append(el("button", { type: "button", class: "seg-btn" + (S.mode === m ? " on" : ""), "aria-pressed": S.mode === m ? "true" : "false",
          title: m === "order" ? "Every message gets the same time on screen" : "Messages appear when they really did",
          onClick: () => { S.mode = m; if (m === "time") S.clock = clockAt(S.cursor); drawControls(); drawTimeline(); } }, label));
      });
      controls.append(
        DF.button("⏮", () => { pause(); S.follow = false; seek(0); }, "icon small", { "aria-label": "Back to the start", title: "Start" }),
        DF.button("◀", () => stepBy(-1), "icon small", { "aria-label": "Previous message", title: "Previous message (←)" }),
        playBtn,
        DF.button("▶", () => stepBy(1), "icon small", { "aria-label": "Next message", title: "Next message (→)" }),
        DF.button("⏭", () => { pause(); seek(S.events.length); }, "icon small", { "aria-label": "Jump to the end", title: "End" }),
        range, posLabel,
        S.status === "running" && !S.follow ? liveBtn : null,
        el("span", { class: "spacer" }), modeSeg, speedSeg);
      syncControls();
    }

    function syncControls() {
      range.max = String(S.events.length);
      range.value = String(S.cursor);
      playBtn.textContent = S.playing ? "Pause" : S.cursor >= S.events.length && S.status !== "running" ? "Replay" : "Play";
      playBtn.setAttribute("aria-label", playBtn.textContent);
      const done = [...M.calls.values()].filter((c) => c.end !== undefined && c.end < S.cursor).length;
      const t = S.mode === "time" ? S.clock : clockAt(S.cursor);
      posLabel.textContent = `${done} of ${M.calls.size} messages · +${DF.duration(t)}`;
    }

    function clockAt(c) {
      return c > 0 && S.events[c - 1] ? S.events[c - 1].t_ms || 0 : 0;
    }

    // ── playback ───────────────────────────────────────────────────────────────
    let timer = null;
    let last = 0;

    function togglePlay() { if (S.playing) pause(); else play(); }

    function play() {
      if (S.cursor >= S.events.length && S.status !== "running") seek(0);
      S.playing = true;
      S.follow = false;
      S.acc = 0;
      if (S.mode === "time") S.clock = clockAt(S.cursor);
      last = performance.now();
      clearInterval(timer);
      timer = setInterval(tick, 50);
      drawControls();
    }

    function pause() {
      if (!S.playing) return;
      S.playing = false;
      clearInterval(timer);
      timer = null;
      syncControls();
    }

    function tick() {
      const now = performance.now();
      const dt = (now - last) * S.speed;
      last = now;
      const before = S.cursor;
      if (S.mode === "order") {
        S.acc += dt;
        while (S.cursor < S.events.length) {
          const need = PACE[S.events[S.cursor].type] || 150;
          if (S.acc < need) break;
          S.acc -= need;
          S.cursor++;
        }
      } else {
        S.clock += dt;
        while (S.cursor < S.events.length && (S.events[S.cursor].t_ms || 0) <= S.clock) S.cursor++;
      }
      if (S.cursor >= S.events.length && S.status !== "running") {
        S.playing = false;
        clearInterval(timer);
        timer = null;
      }
      if (S.cursor !== before) render(true);
      else { syncTimeline(); syncControls(); }
    }

    function seek(c) {
      S.cursor = Math.max(0, Math.min(S.events.length, c));
      S.clock = clockAt(S.cursor);
      S.acc = 0;
      render(false);
    }

    function seekClock(t) {
      S.clock = Math.max(0, t);
      let c = 0;
      while (c < S.events.length && (S.events[c].t_ms || 0) <= S.clock) c++;
      S.cursor = c;
      render(false);
    }

    function stepBy(dir) {
      pause();
      S.follow = false;
      if (dir > 0) {
        const next = M.stops.find((s) => s > S.cursor);
        seek(next === undefined ? S.events.length : next);
      } else {
        const prev = M.stops.filter((s) => s < S.cursor).pop();
        seek(prev === undefined ? 0 : prev);
      }
      scrollToLatest();
    }

    // ── sync conversation with the cursor ──────────────────────────────────────
    let latestItem = null;
    function syncConversation() {
      latestItem = null;
      for (const item of M.items) {
        const shown = item.start < S.cursor;
        item.node.classList.toggle("is-hidden", !shown);
        if (item.kind === "call") {
          const thinking = shown && (item.end === undefined || item.end >= S.cursor);
          item.node.classList.toggle("is-thinking", thinking);
        }
        item.node.classList.toggle("is-latest", false);
        if (shown) latestItem = item;
      }
      if (latestItem && S.cursor < S.events.length) latestItem.node.classList.add("is-latest");
      feedbackBox.classList.toggle("is-hidden", S.status === "running" || S.cursor < S.events.length);
    }

    function render(auto) {
      drawCanvas();
      syncTimeline();
      syncConversation();
      syncControls();
      if (auto) scrollToLatest();
    }

    function scrollToLatest() {
      if (!latestItem) return;
      const node = latestItem.node;
      const bottom = node.offsetTop + node.offsetHeight + 16;
      if (bottom > conv.scrollTop + conv.clientHeight || node.offsetTop < conv.scrollTop) {
        conv.scrollTop = Math.max(0, bottom - conv.clientHeight);
      }
    }

    function scrollToItem(item, flash) {
      const node = item.node;
      conv.scrollTop = Math.max(0, node.offsetTop - 24);
      if (flash) {
        node.classList.remove("flash");
        void node.offsetWidth; // restart the animation
        node.classList.add("flash");
      }
    }

    function selectCall(item, moveCursor) {
      S.selectedCall = item;
      for (const c of M.calls.values()) c.node.classList.toggle("selected", c === item);
      if (moveCursor) {
        pause();
        S.follow = false;
        seek((item.end === undefined ? item.start : item.end) + 1);
        drawControls();
      } else render(false);
      scrollToItem(item, true);
    }

    function jumpToStep(path) {
      const item = M.stepItems.get(path) || M.items.find((i) => i.path === path);
      if (!item) { DF.toast("That step hasn't run in this replay"); return; }
      if (item.start >= S.cursor) { pause(); S.follow = false; seek(item.start + 1); drawControls(); }
      scrollToItem(item, true);
    }

    // The bubble an agent's context came from: its latest finished call before this one.
    function contextSource(item, agent) {
      let found = null;
      for (const c of M.calls.values()) {
        if (c.agent === agent && c.ci < item.ci && c.end !== undefined && c.end < item.start) found = c;
      }
      return found;
    }

    function highlightContext(item, agent, on) {
      const src = contextSource(item, agent);
      if (src) src.node.classList.toggle("context-glow", on);
      const bar = tl.bars.find((b) => b._item === src);
      if (bar) bar.classList.toggle("glow", on);
    }

    // ── keyboard: space plays, arrows step ─────────────────────────────────────
    const onKey = (ev) => {
      const t = ev.target;
      if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.tagName === "SELECT" || t.isContentEditable)) return;
      if (document.querySelector(".modal-backdrop")) return;
      if (ev.key === " " && t.tagName !== "BUTTON") { ev.preventDefault(); togglePlay(); }
      else if (ev.key === "ArrowRight" && !ev.altKey) { ev.preventDefault(); stepBy(1); }
      else if (ev.key === "ArrowLeft" && !ev.altKey) { ev.preventDefault(); stepBy(-1); }
    };
    window.addEventListener("keydown", onKey);

    // ── live polling ───────────────────────────────────────────────────────────
    let pollTimer = null;
    let alive = true;
    async function poll() {
      if (!alive) return;
      let d;
      try {
        d = await DF.api(`/api/runs/${encodeURIComponent(runId)}?since=${S.events.length}`);
      } catch (e) {
        pollTimer = setTimeout(poll, 1500);
        return;
      }
      if (!alive) return;
      const grew = (d.events || []).length > 0;
      if (grew) ingest(d.events);
      if (d.status !== "running") {
        S.status = d.status;
        S.error = d.error;
        S.record = d.record || S.record;
        S.saved = Boolean(d.saved);
        if (d.feedback) S.feedback = d.feedback;
        for (const c of M.calls.values()) markAgreement(c);
        M.items.filter((i) => i.kind === "final").forEach(drawFinal);
        drawHead();
        drawFeedback();
        if (S.follow) { S.follow = false; S.cursor = S.events.length; }
        drawControls();
        drawTimeline();
        render(true);
        if (!d.saved && d.status === "done") setTimeout(refetchSaved, 600);
        return;
      }
      if (grew) {
        if (S.follow) { S.cursor = S.events.length; S.clock = clockAt(S.cursor); }
        drawHead();
        drawTimeline();
        render(S.follow);
      }
      pollTimer = setTimeout(poll, 400);
    }

    // A run that just finished may be saved a moment after the tracker reports it done.
    async function refetchSaved() {
      if (!alive) return;
      try {
        const d = await DF.api(`/api/runs/${encodeURIComponent(runId)}?since=${S.events.length}`);
        if (d.saved) { S.saved = true; S.feedback = d.feedback || {}; drawHead(); drawFeedback(); }
      } catch (e) { /* keep what we have */ }
    }

    DF.onLeave(() => {
      alive = false;
      clearInterval(timer);
      clearTimeout(pollTimer);
      window.removeEventListener("keydown", onKey);
    });

    // ── first paint ────────────────────────────────────────────────────────────
    questionItem();
    ingest(first.events || []);
    S.cursor = S.events.length; // a finished run opens on the whole conversation
    S.clock = clockAt(S.cursor);
    drawHead();
    drawFeedback();
    drawControls();
    drawTimeline();
    render(S.follow);
    if (S.status === "running") pollTimer = setTimeout(poll, 300);
    else conv.scrollTop = 0;
  };
})();
