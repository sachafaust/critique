/* Canvas editor: agents on the left, the flow canvas in the middle, an inspector on the right. */
"use strict";

(function () {
  const DF = window.DF;
  const { el } = DF;
  DF.views = DF.views || {};

  const PALETTE = ["parallel", "sequential", "single", "synthesize", "vote", "debate_judge", "peer_review", "iterate_until"];

  DF.views.editor = async function editor(root, params) {
    await DF.loadMeta();
    const ref = (params && params.ref) || "new";
    let raw;
    let origin = "new";
    if (ref === "new") {
      raw = starterFlow();
    } else if (ref === "draft" && DF.scratch.draftFlow) {
      raw = JSON.parse(JSON.stringify(DF.scratch.draftFlow));
      origin = "draft";
    } else {
      const res = await DF.api(`/api/flows/${encodeURIComponent(ref)}`).catch(() => null);
      if (!res || !res.flow) {
        DF.clear(root).append(el("section", { class: "page" }, el("h1", { text: "Flow not found" }),
          el("p", {}, el("a", { href: "#/library", text: "Back to the library" }))));
        return;
      }
      raw = res.flow;
      origin = "saved";
    }

    const S = {
      flow: DF.fromRaw(raw),
      selected: null,
      view: {},
      undo: [],
      redo: [],
      problems: [],
      estimate: null,
      dirty: origin === "draft" || origin === "new",
      timer: null,
    };

    const nameInput = el("input", { class: "flow-name-input", "aria-label": "Flow name", value: S.flow.name || S.flow.id,
      onInput: (e) => { S.flow.name = e.target.value; touch(false); } });
    const validity = el("span", { class: "pill" });
    const estimatePill = el("span", { class: "pill muted" });
    const saveBtn = DF.button("Save", save, "small");
    const runBtn = DF.button("▶ Run and watch", () => DF.openRunDialog(DF.toRaw(S.flow)), "primary run-btn",
      { title: "Ask a question and watch the agents talk it through. Rehearse free, or run with real models." });
    const lastRunLink = el("span", { class: "last-run-slot" });
    const bar = el("header", { class: "editor-bar" },
      el("a", { href: "#/library", class: "back", text: "← Library" }),
      nameInput, validity, estimatePill,
      el("div", { class: "spacer" }),
      el("div", { class: "editor-actions" },
        runBtn, lastRunLink, saveBtn,
        DF.button("Undo", undo, "ghost small", { "aria-label": "Undo", title: "Undo (Ctrl+Z)" }),
        DF.button("YAML", showYaml, "ghost small"),
        DF.button("Save as copy", saveAs, "ghost small")));

    const agentsBox = el("div", { class: "agent-list" });
    const palette = el("div", { class: "palette" });
    const sidebar = el("aside", { class: "sidebar", "aria-label": "Agents and steps" },
      el("div", { class: "side-head" }, el("h2", { text: "Agents" }), DF.button("+ Agent", addAgent, "small")),
      agentsBox,
      el("div", { class: "side-head" }, el("h2", { text: "Add a step" })),
      el("p", { class: "small muted", text: "Adds after the selected step, or at the end. Or use + on the canvas." }),
      palette);
    const canvasArea = el("div", { class: "canvas-area" });
    const inspector = el("aside", { class: "inspector", "aria-label": "Inspector" });
    const problemsBar = el("div", { class: "problems-bar", role: "status" });
    const runsBox = el("section", { class: "runs-strip", "aria-label": "Runs of this flow" });

    // The latest run of this flow, drawn over the canvas, and the list of runs to replay.
    const R = { runs: [], last: null, record: null, overlay: true };

    DF.clear(root).append(el("section", { class: "editor" }, bar,
      el("div", { class: "editor-body" }, sidebar, el("div", { class: "canvas-col" }, canvasArea, problemsBar, runsBox), inspector)));

    root.querySelector(".editor").addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z" && !isTyping(e)) { e.preventDefault(); undo(); }
    });

    for (const type of PALETTE) {
      if (!DF.state.primitives[type]) continue;
      palette.append(el("button", { type: "button", class: "palette-item", onClick: () => insertStep(type, afterSelection()) },
        el("span", { class: "palette-title", text: DF.stepTitle(type) }),
        el("span", { class: "palette-desc", text: DF.state.primitives[type].description })));
    }

    function isTyping(e) { return /input|textarea|select/i.test(e.target.tagName); }
    function snapshot() { S.undo.push(JSON.stringify(S.flow)); if (S.undo.length > 60) S.undo.shift(); S.redo = []; }
    function undo() {
      if (!S.undo.length) return;
      S.redo.push(JSON.stringify(S.flow));
      S.flow = JSON.parse(S.undo.pop());
      S.selected = null;
      touch(true);
    }

    // Structural change: redraw everything. Field edit: redraw the canvas only (keeps focus).
    function touch(structural) {
      S.dirty = true;
      drawCanvas();
      if (structural) { drawAgents(); drawInspector(); }
      else refreshInspectorHead();
      clearTimeout(S.timer);
      S.timer = setTimeout(validate, 250);
    }

    async function validate() {
      const res = await DF.api("/api/validate", { flow: DF.toRaw(S.flow) });
      S.problems = res.problems || [];
      S.estimate = res.estimate;
      validity.className = "pill " + (res.ok ? "good" : "bad");
      validity.textContent = res.ok ? "✓ Ready to run" : `${S.problems.length} to fix`;
      estimatePill.textContent = res.ok ? `${DF.callRange(res.estimate)} · ${DF.costRange(res.estimate)}` : "";
      saveBtn.disabled = !res.ok;
      drawProblems();
      drawCanvas();
    }

    function drawProblems() {
      DF.clear(problemsBar);
      if (!S.problems.length) { problemsBar.classList.add("empty"); return; }
      problemsBar.classList.remove("empty");
      problemsBar.append(el("strong", { text: "To fix: " }));
      S.problems.forEach((p) => problemsBar.append(el("button", {
        type: "button", class: "problem-link",
        onClick: () => {
          if (p.step) select(p.step);
          else if (p.label.startsWith("Agent ")) select("agent:" + p.label.slice(6));
          else select(null);
        },
      }, `${p.label}: ${p.message}`)));
    }

    async function loadRuns() {
      try {
        const res = await DF.api(`/api/runs?flow=${encodeURIComponent(S.flow.id)}`);
        R.runs = res.runs || [];
      } catch (e) { R.runs = []; }
      R.last = R.runs.find((r) => r.calls > 0) || null;
      R.record = null;
      if (R.last) {
        try {
          const full = await DF.api(`/api/runs/${encodeURIComponent(R.last.run_id)}?since=1000000`);
          R.record = full.record || null;
        } catch (e) { R.record = null; }
      }
      drawRuns();
      drawCanvas();
    }

    function drawRuns() {
      DF.clear(runsBox);
      DF.clear(lastRunLink);
      if (R.last) {
        lastRunLink.append(DF.button("Replay last run", () => DF.go(`#/replay/${R.last.run_id}`), "small",
          { title: `${R.last.question} · ${DF.when(R.last.started_at)}` }));
      }
      const head = el("div", { class: "runs-head" },
        el("h2", { text: "Runs of this flow" }),
        el("span", { class: "muted small", text: R.runs.length ? "Open one to replay the agents talking, step by step." : "" }),
        el("span", { class: "spacer" }),
        R.record ? el("label", { class: "toggle small" },
          el("input", { type: "checkbox", checked: R.overlay, onChange: (e) => { R.overlay = e.target.checked; drawCanvas(); } }),
          " Show the last run on the canvas") : null);
      runsBox.append(head);
      if (!R.runs.length) {
        runsBox.append(el("div", { class: "runs-empty" },
          el("p", {}, "No runs yet. Run it to watch each agent answer, read the others and land on a decision. ",
            "A rehearsal is free: offline answers, same conversation."),
          DF.button("▶ Rehearse or run", () => DF.openRunDialog(DF.toRaw(S.flow)), "primary small")));
        return;
      }
      const list = el("div", { class: "run-cards" });
      for (const r of R.runs.slice(0, 8)) {
        list.append(el("a", { class: "run-card", href: `#/replay/${r.run_id}`, title: "Replay this run" },
          el("div", { class: "run-card-top" },
            el("span", { class: "muted small", text: DF.when(r.started_at) }),
            r.rehearsal ? DF.badge("rehearsal", "muted") : null,
            r.mode === "host" ? DF.badge("host", "muted") : null,
            r.errors ? DF.badge(`${r.errors} failed`, "warn") : null),
          el("div", { class: "run-card-q", text: r.question }),
          el("div", { class: "run-card-rec" },
            el("strong", { text: r.recommendation || "No clear recommendation" }),
            el("span", { class: "muted small", text: " " + DF.pct(r.confidence) })),
          el("span", { class: "run-card-go small", text: "Replay ▸" })));
      }
      runsBox.append(list);
    }

    function drawCanvas() {
      const problemPaths = new Set(S.problems.map((p) => p.step).filter(Boolean));
      const ov = R.overlay && R.record ? DF.runOverlay(S.flow, R.record) : null;
      const rendered = DF.renderCanvas(S.flow, {
        editable: true,
        chipNotes: ov && ov.chipNotes, chipTones: ov && ov.chipTones, notes: ov && ov.notes,
        doneChips: ov && ov.doneChips, loopRounds: ov && ov.loopRounds,
        decision: ov ? ov.decision : "", ioState: ov ? { decision: ov.ioState.decision } : null,
        selected: S.selected,
        problems: problemPaths,
        question: ov && R.last ? R.last.question : "your question",
        onSelect: (path) => select(path),
        onInsert: (h) => chooseStep((type) => {
          if (h.inside) insertStep(type, { list: DF.findStep(S.flow.steps, h.inside).args.do, index: Infinity });
          else if (h.before) {
            const loc = DF.locate(S.flow, h.before);
            insertStep(type, loc);
          } else insertStep(type, { list: S.flow.steps, index: Infinity });
        }),
        onDelete: (path) => removeStep(path),
        onMove: (path, dir) => moveStep(path, dir),
      });
      const vp = DF.canvasViewport(rendered, S.view);
      DF.clear(canvasArea).append(vp.frame);
      if (S.selected && !S.selected.startsWith("agent:")) {
        const node = canvasArea.querySelector(`[data-path="${CSS.escape(S.selected)}"]`);
        if (node && document.activeElement && document.activeElement.closest && document.activeElement.closest(".canvas-area")) node.focus();
      }
    }

    function select(path) {
      S.selected = path;
      drawCanvas();
      drawAgents();
      drawInspector();
    }

    function afterSelection() {
      if (S.selected && !S.selected.startsWith("agent:")) {
        const loc = DF.locate(S.flow, S.selected);
        if (loc) return { list: loc.list, index: loc.index + 1 };
      }
      return { list: S.flow.steps, index: Infinity };
    }

    function chooseStep(onPick) {
      const body = el("div", { class: "modal-body pick-grid" });
      const close = DF.modal("Add a step", body);
      PALETTE.filter((t) => DF.state.primitives[t]).forEach((type) => body.append(el("button", {
        type: "button", class: "palette-item", onClick: () => { close(); onPick(type); },
      }, el("span", { class: "palette-title", text: DF.stepTitle(type) }),
      el("span", { class: "palette-desc", text: DF.state.primitives[type].description }))));
    }

    function defaultStep(type) {
      const names = Object.keys(S.flow.agents);
      const first = names[0] || "";
      const args = DF.blankArgs(type);
      if (type === "single" || type === "synthesize") args.agent = type === "synthesize" ? names[names.length - 1] || "" : first;
      if (type === "parallel" || type === "sequential") args.agents = names.slice(0, Math.max(1, names.length - 1));
      if (type === "vote") { args.agents = names.slice(); args.options = ["yes", "no"]; }
      if (type === "debate_judge") {
        const half = Math.max(1, Math.floor((names.length - 1) / 2));
        args.for = names.slice(0, half);
        args.against = names.slice(half, Math.max(half + 1, names.length - 1));
        args.judge = names[names.length - 1] || "";
      }
      if (type === "iterate_until") {
        args.do = [{ type: "single", args: Object.assign(DF.blankArgs("single"), { agent: first }) }];
        args.until = { agents: first ? [first] : [], field: "confidence", aggregate: "mean", gte: 0.8 };
      }
      return { type, args };
    }

    function pathOf(list, index) {
      let found = null;
      DF.walk(S.flow.steps, "steps", (step, p) => { if (step === list[index]) found = p; });
      return found;
    }

    function insertStep(type, where) {
      snapshot();
      const step = defaultStep(type);
      const list = where.list;
      const index = Math.min(where.index, list.length);
      list.splice(index, 0, step);
      S.selected = pathOf(list, index);
      touch(true);
    }

    function removeStep(path) {
      const loc = DF.locate(S.flow, path);
      if (!loc) return;
      snapshot();
      loc.list.splice(loc.index, 1);
      S.selected = null;
      touch(true);
    }

    function moveStep(path, dir) {
      const loc = DF.locate(S.flow, path);
      if (!loc) return;
      const to = loc.index + dir;
      if (to < 0 || to >= loc.list.length) return;
      snapshot();
      const [step] = loc.list.splice(loc.index, 1);
      loc.list.splice(to, 0, step);
      S.selected = pathOf(loc.list, to);
      touch(true);
    }

    function wrapInLoop(path) {
      const loc = DF.locate(S.flow, path);
      if (!loc) return;
      snapshot();
      const step = loc.list[loc.index];
      const agents = DF.stepAgents(step);
      const loop = defaultStep("iterate_until");
      loop.args.do = [step];
      loop.args.until.agents = agents.slice(-1);
      loc.list[loc.index] = loop;
      S.selected = pathOf(loc.list, loc.index);
      touch(true);
    }

    function unwrapLoop(path) {
      const loc = DF.locate(S.flow, path);
      if (!loc) return;
      snapshot();
      const loop = loc.list[loc.index];
      loc.list.splice(loc.index, 1, ...(loop.args.do || []));
      S.selected = null;
      touch(true);
    }

    // ── agents ──
    function drawAgents() {
      DF.clear(agentsBox);
      const colors = DF.agentColors(Object.keys(S.flow.agents));
      for (const [name, agent] of Object.entries(S.flow.agents)) {
        const selected = S.selected === "agent:" + name;
        const ready = agent.model === "fake" || DF.modelReady(agent.model);
        agentsBox.append(el("button", {
          type: "button", class: "agent-row" + (selected ? " selected" : ""), "aria-pressed": selected ? "true" : "false",
          onClick: () => select("agent:" + name),
        },
        DF.avatar(name, colors[name]),
        el("span", { class: "agent-row-text" },
          el("span", { class: "agent-row-name", text: name }),
          el("span", { class: "agent-row-sub", text: [DF.personaName(agent.persona), DF.modelLabel(agent.model)].filter(Boolean).join(" · ") })),
        ready ? null : el("span", { class: "dot-warn", title: "No API key for this model", "aria-label": "No API key" })));
      }
    }

    function addAgent() {
      snapshot();
      let i = Object.keys(S.flow.agents).length + 1;
      while (S.flow.agents["agent" + i]) i += 1;
      const ready = DF.state.meta.models.find((m) => m.available && m.provider !== "fake");
      S.flow.agents["agent" + i] = { persona: "", model: ready ? ready.alias : "sonnet", role: "", temperature: "", max_tokens: "", frame: false };
      S.selected = "agent:agent" + i;
      touch(true);
    }

    function renameAgent(oldName, newName) {
      newName = newName.trim().replace(/\s+/g, "_");
      if (!newName || newName === oldName || S.flow.agents[newName]) return false;
      snapshot();
      const rebuilt = {};
      for (const [n, a] of Object.entries(S.flow.agents)) rebuilt[n === oldName ? newName : n] = a;
      S.flow.agents = rebuilt;
      const swap = (v) => (v === oldName ? newName : v);
      DF.walk(S.flow.steps, "steps", (step) => {
        for (const field of DF.state.primitives[step.type].fields) {
          const v = step.args[field.name];
          if (field.kind === "agent") step.args[field.name] = swap(v);
          if (field.kind === "agents") step.args[field.name] = (v || []).map(swap);
          if (field.kind === "until" && v) v.agents = (v.agents || []).map(swap);
        }
      });
      S.selected = "agent:" + newName;
      touch(true);
      return true;
    }

    function deleteAgent(name) {
      snapshot();
      delete S.flow.agents[name];
      DF.walk(S.flow.steps, "steps", (step) => {
        for (const field of DF.state.primitives[step.type].fields) {
          const v = step.args[field.name];
          if (field.kind === "agent" && v === name) step.args[field.name] = "";
          if (field.kind === "agents") step.args[field.name] = (v || []).filter((a) => a !== name);
          if (field.kind === "until" && v) v.agents = (v.agents || []).filter((a) => a !== name);
        }
      });
      S.selected = null;
      touch(true);
    }

    // ── inspector ──
    let headSentence = null;
    function refreshInspectorHead() {
      if (!headSentence || !S.selected || S.selected.startsWith("agent:")) return;
      const step = DF.findStep(S.flow.steps, S.selected);
      if (step) headSentence.textContent = DF.describeStep(step);
    }

    function drawInspector() {
      DF.clear(inspector);
      headSentence = null;
      if (S.selected && S.selected.startsWith("agent:")) return agentInspector(S.selected.slice(6));
      const step = S.selected ? DF.findStep(S.flow.steps, S.selected) : null;
      if (step) return stepInspector(step, S.selected);
      flowInspector();
    }

    function field(label, input, hint) {
      return el("label", { class: "field" }, el("span", { class: "field-label", text: label }), input,
        hint ? el("span", { class: "field-hint", text: hint }) : null);
    }

    function flowInspector() {
      const f = S.flow;
      const bind = (obj, key, transform) => (e) => { obj[key] = transform ? transform(e.target.value) : e.target.value; touch(false); };
      inspector.append(
        el("h2", { text: "Flow settings" }),
        el("p", { class: "small muted", text: "Select a step or an agent to edit it." }),
        field("Id", el("input", { value: f.id, spellcheck: "false", onInput: bind(f, "id") }), "Lowercase letters, digits, - or _. Saving uses this name."),
        field("Description", el("textarea", { rows: 3, value: f.description, onInput: bind(f, "description") })),
        field("Use when", el("textarea", { rows: 2, value: f.use_when, onInput: bind(f, "use_when") }), "Plain words on when this flow fits. Used to suggest it."),
        field("Tags", el("input", { value: (f.tags || []).join(", "), onInput: bind(f, "tags", (v) => v.split(",").map((t) => t.trim()).filter(Boolean)) })),
        el("div", { class: "row2" },
          field("Cost cap (USD)", el("input", { type: "number", min: "0.01", step: "0.05", value: f.stop.max_cost_usd, onInput: bind(f.stop, "max_cost_usd") })),
          field("Max calls", el("input", { type: "number", min: "1", max: "500", value: f.stop.max_calls, onInput: bind(f.stop, "max_calls") }))));
    }

    function agentInspector(name) {
      const agent = S.flow.agents[name];
      if (!agent) return flowInspector();
      const colors = DF.agentColors(Object.keys(S.flow.agents));
      const nameInput = el("input", { value: name, spellcheck: "false" });
      nameInput.addEventListener("change", () => { if (!renameAgent(name, nameInput.value)) nameInput.value = name; });
      const personaSelect = el("select", { onChange: (e) => { agent.persona = e.target.value; touch(true); } },
        el("option", { value: "", text: "None: a plain model" }),
        DF.state.meta.personas.map((p) => el("option", { value: p.key, text: p.name, selected: p.key === agent.persona })));
      const modelSelect = el("select", { onChange: (e) => { agent.model = e.target.value; touch(true); } },
        DF.state.meta.models.map((m) => el("option", {
          value: m.alias, selected: m.alias === agent.model,
          text: `${DF.modelLabel(m.alias)}${m.provider === "fake" ? " · free" : m.route === "claude_code" ? " · your Claude login" : m.route === "codex" ? " · your Codex login" : m.available ? " · ready" : " · no key or login"}`,
        })));
      const persona = DF.state.meta.personas.find((p) => p.key === agent.persona);
      const uses = [];
      DF.walk(S.flow.steps, "steps", (step, p) => { if (DF.stepAgents(step).includes(name) || (step.type === "iterate_until" && step.args.until.agents.includes(name))) uses.push(p); });
      inspector.append(
        el("div", { class: "insp-head" }, DF.avatar(name, colors[name], "lg"),
          el("div", {}, el("h2", { text: name }), el("p", { class: "small muted", text: `${uses.length} step${uses.length === 1 ? "" : "s"} use this agent` }))),
        field("Name", nameInput),
        field("Persona", personaSelect, persona ? persona.description : "The agent answers as a careful, independent analyst."),
        field("Model", modelSelect, DF.modelReady(agent.model) || agent.model === "fake" ? "" : `Set ${DF.state.models[agent.model] ? DF.state.models[agent.model].key_env : "its API key"} to run live. Rehearse works without it.`),
        field("Role in this flow", el("textarea", { rows: 4, value: agent.role, onInput: (e) => { agent.role = e.target.value; touch(false); } }), "What this agent does here. It's added to the persona's prompt."),
        el("div", { class: "row2" },
          field("Temperature", el("input", { type: "number", min: "0", max: "2", step: "0.1", value: agent.temperature, placeholder: "default", onInput: (e) => { agent.temperature = e.target.value; touch(false); } })),
          field("Max tokens", el("input", { type: "number", min: "1", step: "100", value: agent.max_tokens, placeholder: "default", onInput: (e) => { agent.max_tokens = e.target.value; touch(false); } }))),
        el("label", { class: "check-row" },
          el("input", { type: "checkbox", checked: Boolean(agent.frame), onChange: (e) => { agent.frame = e.target.checked; touch(true); } }),
          el("span", {}, el("strong", { text: "Ask for a decision frame" }),
            el("span", { class: "small muted", text: " The agent also writes the eigenquestion, a 2x2, where things stand and a resolution. Replays draw it." }))),
        el("div", { class: "insp-actions" }, DF.button("Delete agent", () => deleteAgent(name), "danger small")));
    }

    function agentSelect(value, onPick, allowNone) {
      return el("select", { onChange: (e) => onPick(e.target.value) },
        allowNone ? el("option", { value: "", text: "None" }) : el("option", { value: "", text: "Pick an agent", disabled: true, selected: !value }),
        Object.keys(S.flow.agents).map((n) => el("option", { value: n, text: n, selected: n === value })));
    }

    function agentsPicker(list, onChange) {
      const box = el("div", { class: "agents-picker" });
      const draw = () => {
        DF.clear(box);
        const colors = DF.agentColors(Object.keys(S.flow.agents));
        list.forEach((n, i) => box.append(el("span", { class: "pick-chip", style: DF.hueStyle(colors[n]) },
          el("span", { class: "chip-dot-html" }), n,
          i > 0 ? el("button", { type: "button", class: "mini-btn", "aria-label": `Move ${n} earlier`, onClick: () => { list.splice(i - 1, 0, list.splice(i, 1)[0]); onChange(); draw(); } }, "←") : null,
          el("button", { type: "button", class: "mini-btn", "aria-label": `Remove ${n}`, onClick: () => { list.splice(i, 1); onChange(); draw(); } }, "×"))));
        const rest = Object.keys(S.flow.agents).filter((n) => !list.includes(n));
        if (rest.length) {
          box.append(el("select", { "aria-label": "Add an agent", onChange: (e) => { if (e.target.value) { list.push(e.target.value); onChange(); draw(); } } },
            el("option", { value: "", text: "+ add agent" }), rest.map((n) => el("option", { value: n, text: n }))));
        }
      };
      draw();
      return box;
    }

    function stepInspector(step, path) {
      const prim = DF.state.primitives[step.type];
      const loc = DF.locate(S.flow, path);
      headSentence = el("p", { class: "insp-sentence", text: DF.describeStep(step) });
      const problems = S.problems.filter((p) => p.step === path);
      inspector.append(
        el("div", { class: "insp-kicker", text: path.replace(/steps\[(\d+)\]/g, (m, n) => `Step ${Number(n) + 1}`).replace(/\.iterate_until\.do\[(\d+)\]/g, (m, n) => ` › ${Number(n) + 1}`) }),
        el("h2", { text: DF.stepTitle(step.type) }),
        headSentence,
        problems.length ? el("div", { class: "problems" }, problems.map((p) => el("p", { class: "problem", text: p.message }))) : null,
        lastRunSection(path));
      const edit = () => touch(false);
      const structural = () => touch(true);
      for (const f of prim.fields) {
        const a = step.args;
        const label = f.name === "for" ? "Argue for" : f.name === "against" ? "Argue against" : DF.titleCase(f.name);
        if (step.type === "peer_review" && f.name === "of") {
          if (!Array.isArray(a.of)) a.of = [];
          inspector.append(field("Whose answers", agentsPicker(a.of, () => { touch(false); drawCanvas(); }),
            "Leave empty to have the reviewers rank each other's answers."));
          continue;
        }
        if (step.type === "peer_review" && f.name === "agents") {
          inspector.append(field("Reviewers", agentsPicker(a.agents, () => { touch(false); drawCanvas(); }),
            "Each sees the answers as Response A, B, C, without names, and ranks them."));
          continue;
        }
        if (f.kind === "agent") {
          inspector.append(field(label, agentSelect(a[f.name], (v) => { snapshot(); a[f.name] = v; structural(); }, !f.required)));
        } else if (f.kind === "agents") {
          if (!Array.isArray(a[f.name])) a[f.name] = [];
          inspector.append(field(label, agentsPicker(a[f.name], () => { touch(false); drawCanvas(); }),
            step.type === "sequential" ? "Order matters: each sees the answers before it." : ""));
        } else if (f.kind === "text") {
          inspector.append(field(label === "Instruction" ? "Instruction (optional)" : label,
            el("textarea", { rows: 3, value: a[f.name] || "", placeholder: "Use the default for this step", onInput: (e) => { a[f.name] = e.target.value; edit(); } })));
        } else if (f.kind === "int" || f.kind === "float") {
          inspector.append(field(label, el("input", { type: "number", step: f.kind === "int" ? "1" : "0.05", value: a[f.name],
            onInput: (e) => { a[f.name] = e.target.value === "" ? "" : Number(e.target.value); edit(); } })));
        } else if (f.kind === "choice") {
          inspector.append(field(label, el("select", { onChange: (e) => { a[f.name] = e.target.value; edit(); } },
            (f.choices || []).map((c) => el("option", { value: c, text: c.replace("_", " "), selected: c === a[f.name] })))));
        } else if (f.kind === "options") {
          inspector.append(field(label, el("input", { value: (a[f.name] || []).join(", "), placeholder: "go, wait, no-go",
            onInput: (e) => { a[f.name] = e.target.value.split(",").map((s) => s.trim()).filter(Boolean); edit(); } }),
          "Comma separated. Agents must pick exactly one."));
        } else if (f.kind === "until") {
          const u = a.until;
          inspector.append(el("fieldset", { class: "until" }, el("legend", { text: "Stop repeating when" }),
            field("These agents", agentsPicker(u.agents, () => touch(false))),
            el("div", { class: "row3" },
              field("Measure", el("select", { onChange: (e) => { u.field = e.target.value; edit(); } },
                ["confidence", "score"].map((c) => el("option", { value: c, text: c, selected: c === u.field })))),
              field("Combine", el("select", { onChange: (e) => { u.aggregate = e.target.value; edit(); } },
                ["mean", "min"].map((c) => el("option", { value: c, text: c, selected: c === u.aggregate })))),
              field("At least", el("input", { type: "number", min: "0", max: "1", step: "0.05", value: u.gte,
                onInput: (e) => { u.gte = Number(e.target.value); edit(); } })))));
        } else if (f.kind === "steps") {
          inspector.append(el("p", { class: "small muted", text: `${(a.do || []).length} step(s) inside. Use + inside the frame to add more.` }));
        }
      }
      const actions = el("div", { class: "insp-actions" },
        DF.button("← Move", () => moveStep(path, -1), "small", { disabled: !loc || loc.index === 0 }),
        DF.button("Move →", () => moveStep(path, 1), "small", { disabled: !loc || loc.index >= loc.list.length - 1 }),
        step.type === "iterate_until"
          ? DF.button("Unwrap loop", () => unwrapLoop(path), "small")
          : DF.button("Repeat this step", () => wrapInLoop(path), "small"),
        DF.button("Delete", () => removeStep(path), "danger small"));
      inspector.append(actions);
    }

    // What each agent of this step said in the last run, with a way into the replay.
    function lastRunSection(path) {
      if (!R.record || !R.last) return null;
      const calls = (R.record.contributions || []).filter((c) => c.step === path);
      if (!calls.length) return null;
      const latest = new Map();
      for (const c of calls) latest.set(c.agent + "|" + (c.kind || "answer"), c);
      const colors = DF.agentColors(Object.keys(S.flow.agents));
      const rows = [...latest.values()].map((c) => el("div", { class: "lr-row" },
        DF.avatar(c.agent, colors[c.agent], "xs"),
        el("strong", { text: c.agent }),
        el("span", { class: "lr-rec", text: c.status !== "ok" ? "failed" : c.kind === "review"
          ? ((c.ranking || []).length ? "ranked: " + c.ranking.join(" > ") : "no ranking")
          : (c.vote || c.recommendation || "no clear answer") }),
        c.kind !== "review" && c.confidence !== null && c.confidence !== undefined ? el("span", { class: "muted small", text: DF.pct(c.confidence) }) : null));
      return el("div", { class: "last-run" },
        el("div", { class: "eyebrow", text: `In the last run · ${DF.when(R.last.started_at)}` }),
        rows,
        DF.button("Replay this step ▸", () => DF.go(`#/replay/${R.last.run_id}/${encodeURIComponent(path)}`), "small"));
    }

    // ── save, YAML ──
    async function save() {
      const rawFlow = DF.toRaw(S.flow);
      const res = await DF.api("/api/flows", { flow: rawFlow });
      if (!res.ok) { DF.toast("Not saved: fix the problems first", "bad"); return; }
      S.dirty = false;
      DF.toast("Saved to your flows");
      if (location.hash !== `#/flow/${rawFlow.id}`) history.replaceState(null, "", `#/flow/${rawFlow.id}`);
    }

    function saveAs() {
      const idInput = el("input", { value: S.flow.id + "-copy", spellcheck: "false", "aria-label": "New id" });
      DF.modal("Save as a copy", el("div", { class: "modal-body" }, field("New id", idInput)), (close) => [
        DF.button("Save copy", async () => {
          S.flow.id = idInput.value.trim();
          if (!/copy/i.test(S.flow.name)) S.flow.name = (S.flow.name || S.flow.id) + " (copy)";
          nameInput.value = S.flow.name;
          close();
          await save();
          drawInspector();
        }, "primary"),
      ]);
    }

    async function showYaml() {
      const res = await DF.api("/api/validate", { flow: DF.toRaw(S.flow) });
      const area = el("textarea", { class: "code wide", rows: 24, spellcheck: "false", value: res.yaml, "aria-label": "Flow YAML" });
      const out = el("div", { class: "problems" });
      DF.modal("Flow as YAML", el("div", { class: "modal-body" }, area, out), (close) => [
        DF.button("Apply changes", async () => {
          const parsed = await DF.api("/api/parse-yaml", { yaml: area.value });
          if (!parsed.flow || typeof parsed.flow !== "object") {
            DF.clear(out).append(el("p", { class: "problem", text: (parsed.errors || ["Not valid YAML"]).join("; ") }));
            return;
          }
          snapshot();
          S.flow = DF.fromRaw(parsed.flow);
          nameInput.value = S.flow.name || S.flow.id;
          S.selected = null;
          close();
          touch(true);
        }, "primary"),
      ]);
    }

    drawAgents();
    drawInspector();
    drawRuns();
    drawCanvas();
    validate();
    if (origin === "saved") loadRuns();
  };

  function starterFlow() {
    const ready = DF.state.meta.models.find((m) => m.available && m.provider !== "fake");
    const model = ready ? ready.alias : "sonnet";
    return {
      id: "my-flow",
      name: "My flow",
      agents: {
        optimist: { model, role: "Make the strongest case for acting now." },
        skeptic: { model, role: "Find what could go wrong and what we don't know." },
        chair: { model, role: "Decide. State the confidence and the dissent." },
      },
      steps: [{ parallel: ["optimist", "skeptic"] }, { synthesize: "chair" }],
      stop: { max_cost_usd: 1.0, max_calls: 50 },
    };
  }
})();
