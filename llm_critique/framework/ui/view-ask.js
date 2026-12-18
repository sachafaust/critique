/* Ask: start from the decision, not the YAML. Describe what you're deciding, get flows that
 * fit (and, with a model key, a custom flow drafted for you), then rehearse, run or shape it. */
"use strict";

(function () {
  const DF = window.DF;
  const { el } = DF;

  DF.views = DF.views || {};

  const KEY = "df.ask";
  const EXAMPLES = [
    "Should we migrate our billing service to a managed Postgres before Q3?",
    "Do we launch the new pricing in Europe now or wait for the US results?",
    "Which of three vendors should run our incident on-call tooling?",
  ];

  function load() {
    try { return JSON.parse(sessionStorage.getItem(KEY) || "null") || { thread: [] }; } catch (e) { return { thread: [] }; }
  }
  function store(state) {
    try { sessionStorage.setItem(KEY, JSON.stringify(state)); } catch (e) { /* storage full or disabled */ }
  }

  function stepTypes(raw) {
    const out = [];
    try { DF.walk(DF.fromRaw(raw).steps, "steps", (s) => out.push(s.type)); } catch (e) { /* unknown shape */ }
    return out;
  }

  // One line on what changed between two versions of a flow.
  function diffSummary(before, after) {
    if (!before) return "";
    const a = Object.keys(before.agents || {});
    const b = Object.keys(after.agents || {});
    const added = b.filter((x) => !a.includes(x));
    const removed = a.filter((x) => !b.includes(x));
    const parts = [];
    if (added.length) parts.push("added " + added.join(", "));
    if (removed.length) parts.push("removed " + removed.join(", "));
    const sa = stepTypes(before);
    const sb = stepTypes(after);
    if (sa.join() !== sb.join()) parts.push(`steps ${sa.map(DF.stepTitle).join(" → ") || "none"} became ${sb.map(DF.stepTitle).join(" → ")}`);
    const changedModels = b.filter((x) => a.includes(x) && (before.agents[x] || {}).model !== (after.agents[x] || {}).model);
    if (changedModels.length) parts.push("new models for " + changedModels.join(", "));
    return parts.length ? "Changed: " + parts.join("; ") + "." : "Same shape; wording or settings changed.";
  }

  DF.views.ask = async function ask(root) {
    await DF.loadMeta();
    const meta = DF.state.meta;
    const state = load();
    let busy = false;

    const threadEl = el("div", { class: "ask-thread", "aria-live": "polite" });
    const input = el("textarea", { rows: 2, class: "ask-input", "aria-label": "Message",
      onKeydown: (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } } });
    const sendBtn = DF.button("Send", () => send(), "primary");
    const composerNote = el("p", { class: "muted small composer-note" });
    const composer = el("div", { class: "composer" }, el("div", { class: "composer-row" }, input, sendBtn), composerNote);
    const page = el("div", { class: "ask" }, threadEl, composer);
    root.append(page);

    const hasQuestion = () => state.thread.some((m) => m.kind === "question");
    const question = () => (state.thread.find((m) => m.kind === "question") || {}).text || "";
    const latestFlow = () => {
      for (let i = state.thread.length - 1; i >= 0; i--) {
        const m = state.thread[i];
        if (m.kind === "draft" && m.flow) return m.flow;
      }
      const s = state.thread.find((m) => m.kind === "suggestions");
      return s && s.items.length ? s.items[0].flow : null;
    };

    function drawComposer() {
      if (!hasQuestion()) {
        input.placeholder = "What are you deciding? Give the context the agents need.";
        composerNote.textContent = "Enter to send, Shift+Enter for a new line.";
        sendBtn.textContent = "Find flows";
      } else if (meta.draft_model) {
        input.placeholder = "Ask for changes, e.g. “add a CFO voice”, “make it cheaper”, “loop until 85% confident”";
        composerNote.textContent = `${DF.titleCase(meta.draft_model)} edits the latest flow above. Each change shows its cost before anything runs.`;
        sendBtn.textContent = "Change it";
      } else {
        input.placeholder = "Add an API key to describe changes in words";
        composerNote.textContent = "With ANTHROPIC_API_KEY or OPENAI_API_KEY set, a model can design and edit flows from your words. Until then, open a flow on the canvas to shape it.";
        sendBtn.textContent = "Change it";
      }
      input.disabled = busy || (hasQuestion() && !meta.draft_model);
      sendBtn.disabled = input.disabled;
    }

    async function send(textArg) {
      const text = (textArg !== undefined ? textArg : input.value).trim();
      if (!text || busy) return;
      input.value = "";
      if (!hasQuestion()) await askQuestion(text);
      else await refine(text);
    }

    async function askQuestion(text) {
      state.thread = [{ kind: "question", text }];
      DF.scratch.lastQuestion = text;
      busy = true;
      draw();
      try {
        const [res, past] = await Promise.all([DF.api("/api/suggest", { question: text }), DF.api("/api/decisions")]);
        const key = text.trim().toLowerCase().replace(/\s+/g, " ");
        const match = (past.decisions || []).find((d) => d.key === key);
        state.thread.push({ kind: "suggestions", items: res.suggestions || [], past: match ? { count: match.count, latest: match.latest } : null });
      } catch (e) {
        state.thread.push({ kind: "error", text: "Couldn't load suggestions: " + e.message });
      }
      busy = false;
      store(state);
      draw();
    }

    async function draft(message) {
      const base = message ? latestFlow() : null;
      if (message) state.thread.push({ kind: "user", text: message });
      busy = true;
      draw();
      try {
        const res = await DF.api("/api/draft", { question: question(), message: message || "", flow: base });
        if (res.ok) {
          state.thread.push({ kind: "draft", flow: res.flow, why: res.why, estimate: res.estimate, model: res.model,
            cost_usd: res.cost_usd, diff: diffSummary(base, res.flow) });
        } else if (res.reason === "no_model") {
          state.thread.push({ kind: "error", text: "No model with an API key is available to draft a flow." });
        } else {
          const probs = (res.problems || []).map((p) => `${p.label}: ${p.message}`);
          state.thread.push({ kind: "error", text: "The draft didn't come out valid after a few tries.", details: probs.length ? probs : res.errors });
        }
      } catch (e) {
        state.thread.push({ kind: "error", text: "Drafting failed: " + e.message });
      }
      busy = false;
      store(state);
      draw();
    }

    const refine = (text) => draft(text);

    async function run(raw, fake) {
      const res = await DF.api("/api/run", { flow: raw, question: question(), fake });
      if (!res.ok) { DF.toast((res.errors || ["Could not start"]).join("; "), "bad"); return; }
      DF.go(`#/replay/${res.run_id}`);
    }

    function openOnCanvas(raw) {
      DF.scratch.draftFlow = raw;
      DF.scratch.lastQuestion = question();
      DF.go("#/flow/draft");
    }

    function candidate(raw, opts) {
      const est = opts.estimate;
      const agents = Object.entries(raw.agents || {});
      const colors = DF.agentColors(agents.map(([n]) => n));
      const models = [...new Set(agents.map(([, a]) => a.model))];
      const missing = models.filter((m) => !DF.modelReady(m) && m !== "fake");
      return el("article", { class: "candidate" + (opts.custom ? " custom" : "") },
        el("button", { type: "button", class: "flow-thumb", onClick: () => openOnCanvas(raw), "aria-label": `Open ${raw.name || raw.id} on the canvas` },
          DF.miniCanvas(raw)),
        el("div", { class: "cand-body" },
          el("div", { class: "cand-title" }, el("strong", { text: raw.name || raw.id }),
            opts.custom ? DF.badge("custom", "accent") : null, opts.top ? DF.badge("best fit", "good") : null),
          opts.reason ? el("p", { class: "small", text: opts.reason }) : null,
          opts.diff ? el("p", { class: "small diff", text: opts.diff }) : null,
          el("div", { class: "agent-dots" }, agents.map(([n, a]) =>
            el("span", { class: "agent-dot", style: DF.hueStyle(colors[n]), title: `${n}${a.persona ? " · " + DF.personaName(a.persona) : ""} · ${a.model}` }, n))),
          el("p", { class: "small muted", text: `${DF.callRange(est)} · ${DF.costRange(est)} live${missing.length ? ` · needs a key for ${missing.join(", ")}` : ""}` }),
          el("div", { class: "row-gap" },
            DF.button("Rehearse free", () => run(raw, true), "small"),
            DF.button(`Run live · ${DF.costRange(est)}`, () => run(raw, false), "small primary", { disabled: missing.length > 0,
              title: missing.length ? "Add the API key for " + missing.join(", ") : "Sends the question to each agent's model" }),
            DF.button("Open on canvas", () => openOnCanvas(raw), "small ghost"))));
    }

    function assistant(...children) {
      return el("div", { class: "msg-assistant" }, el("div", { class: "assistant-mark", "aria-hidden": "true", text: "◆" }), el("div", { class: "assistant-body" }, children));
    }

    function draw() {
      DF.clear(threadEl);
      // Before a question, the box to type it sits right under the heading, where you look
      // first; once there is a conversation it moves to the bottom like any chat.
      const start = !hasQuestion();
      composer.classList.toggle("composer-hero", start);
      if (start) {
        threadEl.append(el("div", { class: "ask-hero" },
          el("h1", { text: "What are you deciding?" }),
          el("p", { class: "muted", text: "Describe the decision. You'll get flows of agents that fit it, see what each costs, and can rehearse any of them for free before running it live." }),
          composer,
          el("div", { class: "examples" }, el("span", { class: "examples-label", text: "Or try" }),
            EXAMPLES.map((q) => el("button", { type: "button", class: "example", title: q, onClick: () => send(q) }, q)))));
        recent();
      } else if (composer.parentNode !== page) {
        page.append(composer);
      }
      for (const m of state.thread) {
        if (m.kind === "question") {
          threadEl.append(el("div", { class: "msg-user" }, el("div", { class: "bubble user" }, el("div", { class: "bubble-body" }, DF.markdown(m.text)))));
        } else if (m.kind === "user") {
          threadEl.append(el("div", { class: "msg-user" }, el("div", { class: "bubble user small-bubble", text: m.text })));
        } else if (m.kind === "suggestions") {
          const intro = m.items.length
            ? "These flows fit. Rehearse one for free, run it live, or open it on the canvas to shape it."
            : "None of your saved flows is a clear fit.";
          threadEl.append(assistant(
            el("p", { text: intro }),
            m.past ? el("p", { class: "small" }, `You've asked this before (${m.past.count} run${m.past.count > 1 ? "s" : ""}, latest answer “${m.past.latest.recommendation || "none"}”). `,
              el("a", { href: `#/replay/${m.past.latest.run_id}`, text: "Replay the latest" })) : null,
            el("div", { class: "candidates" }, m.items.map((s, i) => candidate(s.flow, { estimate: s.estimate, reason: s.reason, top: i === 0 && s.score > 0 }))),
            meta.draft_model
              ? el("div", { class: "draft-offer" },
                DF.button(`Design a custom flow with ${DF.titleCase(meta.draft_model)}`, () => draft(""), "accent small", { disabled: busy }),
                el("span", { class: "muted small", text: "One model call, usually a few cents. You see the flow and its cost before anything runs." }))
              : el("p", { class: "muted small", text: "Tip: with an API key set, a model can design a custom flow for this question." })));
        } else if (m.kind === "draft") {
          threadEl.append(assistant(
            el("p", {}, m.why ? m.why : "Here's a flow designed for this decision."),
            candidate(m.flow, { estimate: m.estimate, custom: true, diff: m.diff }),
            el("p", { class: "muted small", text: `Drafted by ${DF.titleCase(m.model)}${m.cost_usd ? " for " + DF.money(m.cost_usd, 3) : ""}.` })));
        } else if (m.kind === "error") {
          threadEl.append(assistant(el("p", { class: "warn-text", text: m.text }),
            m.details && m.details.length ? el("ul", { class: "small" }, m.details.slice(0, 6).map((d) => el("li", { text: d }))) : null));
        }
      }
      if (busy) threadEl.append(assistant(el("span", { class: "typing", "aria-label": "working" }, el("i"), el("i"), el("i"))));
      if (hasQuestion()) {
        threadEl.append(el("div", { class: "ask-reset" }, DF.button("Start a new question", () => { state.thread = []; store(state); draw(); input.focus(); }, "ghost small")));
      }
      drawComposer();
      const last = threadEl.lastElementChild;
      if (last && hasQuestion()) last.scrollIntoView({ block: "end" });
    }

    async function recent() {
      let past;
      try { past = await DF.api("/api/decisions"); } catch (e) { return; }
      const all = past.decisions || [];
      const items = all.slice(0, 6);
      if (!items.length || hasQuestion()) return;
      const hero = threadEl.querySelector(".ask-hero");
      if (!hero) return;
      hero.append(el("section", { class: "recent", "aria-label": "Recent decisions" },
        el("div", { class: "recent-head" },
          el("h2", { text: "Recent decisions" }),
          el("span", { class: "spacer" }),
          el("a", { href: "#/runs", class: "small", text: "All runs" }),
          el("a", { href: "#/notebook", class: "small", text: "Notebook" })),
        el("div", { class: "recent-list" }, items.map(decisionCard)),
        all.length > items.length ? el("a", { class: "recent-more small", href: "#/notebook", text: `${all.length - items.length} more in the notebook` }) : null));
    }

    // One past decision: the question, the answer it came to, and a way into the replay.
    function decisionCard(d) {
      const r = d.latest || {};
      const answer = r.recommendation || (r.stop_reason && r.stop_reason !== "completed" ? `No answer (${r.stop_reason})` : "No answer recorded");
      const long = (d.question || "").length > 150 || answer.length > 260;
      const toggle = long ? el("button", { type: "button", class: "btn ghost small recent-toggle", "aria-expanded": "false" }, "Show all") : null;
      const card = el("article", { class: "recent-card" + (r.rehearsal ? " is-rehearsal" : "") },
        el("a", { class: "recent-q", href: `#/replay/${r.run_id}`, title: "Replay how the agents got there", text: d.question }),
        el("div", { class: "recent-a" },
          el("span", { class: "recent-a-label", text: "Answer" }),
          el("p", { class: "recent-a-text", text: answer })),
        r.eigenquestion ? el("p", { class: "recent-eq small" }, el("span", { class: "muted", text: "The question underneath: " }), el("strong", { text: r.eigenquestion })) : null,
        el("div", { class: "recent-meta small muted" },
          r.confidence !== null && r.confidence !== undefined ? el("span", { class: "conf", title: "Confidence" }, DF.bar(r.confidence), el("span", { text: DF.pct(r.confidence) })) : null,
          el("span", { text: r.flow_name || r.flow_id || "flow" }),
          d.count > 1 ? el("span", { text: `${d.count} runs` }) : null,
          r.rehearsal ? DF.badge("rehearsal", "muted") : null,
          el("span", { text: DF.when(d.last_at) })),
        el("div", { class: "recent-actions" },
          el("a", { class: "btn primary small", href: `#/replay/${r.run_id}` }, "Replay the conversation ▸"),
          el("button", { type: "button", class: "btn small", title: "Find flows for this question again", onClick: () => send(d.question) }, "Ask again"),
          toggle));
      if (toggle) {
        toggle.addEventListener("click", () => {
          const open = card.classList.toggle("is-open");
          toggle.setAttribute("aria-expanded", open ? "true" : "false");
          toggle.textContent = open ? "Show less" : "Show all";
        });
      }
      return card;
    }

    if (DF.scratch.askQuestion) {
      const q = DF.scratch.askQuestion;
      DF.scratch.askQuestion = null;
      await askQuestion(q);
    } else draw();
    if (!hasQuestion()) input.focus();
  };
})();
