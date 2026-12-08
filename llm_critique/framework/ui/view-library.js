/* Library: every flow as a card with its shape, cost range and last result. */
"use strict";

(function () {
  const DF = window.DF;
  const { el } = DF;

  DF.views = DF.views || {};

  DF.views.library = async function library(root) {
    await DF.loadMeta();
    const flows = DF.state.meta.flows;
    let query = "";
    let tag = "";
    const tags = [...new Set(flows.flatMap((f) => f.tags || []))].sort();

    const grid = el("div", { class: "card-grid" });
    const search = el("input", {
      type: "search", class: "search", placeholder: "Search flows", "aria-label": "Search flows",
      onInput: (e) => { query = e.target.value.toLowerCase(); draw(); },
    });
    const tagRow = el("div", { class: "chips-row", role: "group", "aria-label": "Filter by tag" });
    const drawTags = () => {
      DF.clear(tagRow);
      for (const t of ["", ...tags]) {
        tagRow.append(el("button", {
          type: "button", class: "filter-chip" + (tag === t ? " on" : ""), "aria-pressed": tag === t ? "true" : "false",
          onClick: () => { tag = t; drawTags(); draw(); },
        }, t || "All"));
      }
    };

    function card(f) {
      const last = f.last_run;
      const agents = Object.entries((f.raw && f.raw.agents) || {});
      const colors = DF.agentColors(agents.map(([n]) => n));
      const open = () => DF.go(`#/flow/${encodeURIComponent(f.id)}`);
      return el("article", { class: "flow-card" },
        el("button", { type: "button", class: "flow-thumb", onClick: open, "aria-label": `Open ${f.name}` },
          DF.miniCanvas(f.raw)),
        el("div", { class: "flow-card-body" },
          el("div", { class: "flow-card-head" },
            el("h3", {}, el("a", { href: `#/flow/${encodeURIComponent(f.id)}`, text: f.name || f.id })),
            DF.badge(f.origin === "user" ? "yours" : "built-in", f.origin === "user" ? "accent" : "")),
          el("p", { class: "clamp-2 muted", text: f.use_when || f.description }),
          el("div", { class: "agent-dots", "aria-label": `${agents.length} agents` },
            agents.slice(0, 8).map(([n, a]) => el("span", {
              class: "agent-dot", style: DF.hueStyle(colors[n]),
              title: `${n} · ${a.persona ? DF.personaName(a.persona) + " · " : ""}${a.model}`,
            })),
            el("span", { class: "muted small", text: `${agents.length} agents` })),
          el("div", { class: "flow-card-meta" },
            f.valid ? el("span", { text: `${DF.callRange(f.estimate)} · ${DF.costRange(f.estimate)}` })
              : DF.badge("needs fixing", "warn"),
            last ? el("a", { class: "last-run", href: `#/replay/${last.run_id}`,
              title: "Replay the last run" },
            `${f.runs} run${f.runs === 1 ? "" : "s"} · last: ${last.recommendation || "no decision"} ${last.confidence != null ? DF.pct(last.confidence) : ""}`)
              : el("span", { class: "muted", text: "not run yet" })),
          el("div", { class: "flow-card-actions" },
            DF.button("Open", open, "small"),
            DF.button("Run", () => DF.openRunDialog(f.raw), "small primary"),
            (f.tags || []).length ? el("span", { class: "tags" }, f.tags.map((t) => DF.badge(t, "tag"))) : null)));
    }

    function draw() {
      DF.clear(grid);
      const shown = flows.filter((f) => {
        if (tag && !(f.tags || []).includes(tag)) return false;
        if (!query) return true;
        const text = `${f.name} ${f.description} ${f.use_when} ${(f.tags || []).join(" ")}`.toLowerCase();
        return text.includes(query);
      });
      if (!shown.length) grid.append(el("p", { class: "muted", text: "No flows match." }));
      shown.forEach((f) => grid.append(card(f)));
    }

    drawTags();
    draw();
    DF.clear(root).append(
      el("section", { class: "page" },
        el("div", { class: "page-head" },
          el("div", {},
            el("h1", { text: "Flow library" }),
            el("p", { class: "muted", text: `${flows.length} flows. Built-in examples plus the ones you save, in ${DF.state.meta.user_flows_dir || "your flows folder"}.` })),
          el("div", { class: "page-actions" },
            DF.button("Describe a decision", () => DF.go("#/ask"), ""),
            DF.button("New flow", () => DF.go("#/flow/new"), "primary"))),
        el("div", { class: "toolbar-row" }, search, tagRow),
        grid));
  };

  // Shared run dialog: question, estimate, rehearse free or run live.
  DF.openRunDialog = async function openRunDialog(raw, presetQuestion) {
    const check = await DF.api("/api/validate", { flow: raw });
    const est = check.estimate;
    const models = [...new Set(Object.values(raw.agents || {}).map((a) => a.model))];
    const missing = models.filter((m) => !DF.modelReady(m) && m !== "fake");
    const question = el("textarea", { rows: 4, class: "wide", placeholder: "What are you deciding?",
      "aria-label": "Question", value: presetQuestion || DF.scratch.lastQuestion || "" });
    const body = el("div", { class: "modal-body" },
      el("p", { class: "muted" }, `${raw.name || raw.id}: ${DF.callRange(est)}, about ${DF.costRange(est)} with real models (cap ${DF.money(raw.stop && raw.stop.max_cost_usd)}).`),
      question,
      check.ok ? null : el("div", { class: "problems" }, (check.problems || []).map((p) => el("p", { class: "problem", text: `${p.label}: ${p.message}` }))),
      missing.length ? el("p", { class: "warn-text" }, `No API key for ${missing.join(", ")}. Rehearse uses the free offline model for every agent.`) : null,
      el("p", { class: "small muted", text: "A live run sends the question to each agent's model provider. Rehearse makes no calls and costs nothing." }));
    DF.modal("Run this flow", body, (close) => [
      DF.button("Rehearse free", () => start(true, close), "", { disabled: !check.ok }),
      DF.button(`Run live · ${DF.costRange(est)}`, () => start(false, close), "primary", { disabled: !check.ok || missing.length > 0 }),
    ]);
    async function start(fake, close) {
      const q = question.value.trim();
      if (!q) { question.focus(); DF.toast("Type the question first", "warn"); return; }
      DF.scratch.lastQuestion = q;
      const res = await DF.api("/api/run", { flow: raw, question: q, fake });
      if (!res.ok) { DF.toast((res.errors || ["Could not start"]).join("; "), "bad"); return; }
      close();
      DF.go(`#/replay/${res.run_id}`);
    }
  };
})();
