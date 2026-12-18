/* Runs: every flow run on this machine, newest first, each one a click away from its replay. */
"use strict";

(function () {
  const DF = window.DF;
  const { el } = DF;

  DF.views = DF.views || {};

  DF.views.runs = async function runs(root) {
    await DF.loadMeta();
    const res = await DF.api("/api/runs");
    const all = res.runs || [];
    const S = { text: "", flow: "", hideRehearsals: false };

    const search = el("input", { type: "search", placeholder: "Search questions and decisions", "aria-label": "Search runs",
      onInput: (e) => { S.text = e.target.value.trim().toLowerCase(); draw(); } });
    const flowIds = [...new Set(all.map((r) => r.flow_id).filter(Boolean))].sort();
    const flowPick = el("select", { "aria-label": "Flow", onChange: (e) => { S.flow = e.target.value; draw(); } },
      el("option", { value: "", text: "Every flow" }),
      flowIds.map((id) => el("option", { value: id, text: (all.find((r) => r.flow_id === id) || {}).flow_name || id })));
    const rehearsals = el("label", { class: "toggle small" },
      el("input", { type: "checkbox", onChange: (e) => { S.hideRehearsals = e.target.checked; draw(); } }), " Hide rehearsals");
    const list = el("div", { class: "runs-list" });

    root.append(el("section", { class: "page runs-page" },
      el("div", { class: "page-head" },
        el("div", {},
          el("h1", { text: "Runs" }),
          el("p", { class: "muted", text: "Every run on this machine. Open one to replay it: each agent's answer, what it read from the others, and how they reached the decision." })),
        DF.button("Ask a new question", () => DF.go("#/ask"), "primary")),
      el("div", { class: "runs-filters" }, search, flowPick, rehearsals),
      list));

    function draw() {
      DF.clear(list);
      const shown = all.filter((r) => {
        if (S.flow && r.flow_id !== S.flow) return false;
        if (S.hideRehearsals && r.rehearsal) return false;
        if (S.text) {
          const hay = `${r.question} ${r.recommendation || ""} ${r.flow_name || ""}`.toLowerCase();
          if (!hay.includes(S.text)) return false;
        }
        return true;
      });
      if (!all.length) {
        list.append(el("div", { class: "empty-state" },
          el("h2", { text: "No runs yet" }),
          el("p", { class: "muted", text: "Ask a question, or open a flow in the library and press Run and watch. A rehearsal is free and shows the whole conversation." }),
          el("div", { class: "row-gap" },
            DF.button("Ask a question", () => DF.go("#/ask"), "primary"),
            DF.button("Open the library", () => DF.go("#/library")))));
        return;
      }
      if (!shown.length) {
        list.append(el("p", { class: "muted pad", text: "No runs match." }));
        return;
      }
      for (const r of shown) {
        list.append(el("a", { class: "run-row", href: `#/replay/${r.run_id}` },
          DF.confidenceRing(r.confidence, 44),
          el("div", { class: "run-row-main" },
            el("div", { class: "run-row-q", text: r.question }),
            el("div", { class: "run-row-rec" },
              el("strong", { text: r.recommendation || "No clear recommendation" }),
              r.decided_by ? el("span", { class: "muted small", text: " · decided by " + r.decided_by }) : null)),
          el("div", { class: "run-row-meta small" },
            el("span", { text: r.flow_name || r.flow_id || "flow" }),
            el("span", { class: "muted", text: `${DF.when(r.started_at)} · ${r.calls} calls · ${r.rehearsal ? "free rehearsal" : DF.money(r.cost_usd, 3)}` }),
            el("span", {},
              r.decision && (r.decision.status !== "proposed" || r.decision.outcome) ? DF.statusBadge(r.decision) : null,
              r.rehearsal ? DF.badge("rehearsal", "muted") : null,
              r.mode === "host" ? DF.badge("host mode", "muted") : null,
              r.errors ? DF.badge(`${r.errors} failed`, "warn") : null)),
          el("span", { class: "run-row-go", text: "Replay ▸" })));
      }
    }
    draw();
  };
})();
