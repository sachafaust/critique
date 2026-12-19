/* Notebook: every decision you've asked, how its answer moved across runs, and replays.
 * Insights: telemetry rolled up from the same history (flows, models, personas). */
"use strict";

(function () {
  const DF = window.DF;
  const { el, svg } = DF;

  DF.views = DF.views || {};

  // Stable colour per recommendation text inside one chart.
  function recColors(runs) {
    const map = {};
    let i = 0;
    for (const r of runs) {
      const key = (r.recommendation || "–").trim().toLowerCase();
      if (map[key] === undefined) map[key] = DF.HUES[i++ % DF.HUES.length];
    }
    return (rec) => map[(rec || "–").trim().toLowerCase()];
  }

  function stars(n) {
    if (!n) return el("span", { class: "muted small", text: "–" });
    const r = Math.round(n);
    return el("span", { class: "stars-static", title: `${n} of 5`, "aria-label": `${n} of 5` }, "★".repeat(r) + "☆".repeat(5 - r));
  }

  function emptyState(title, text, actions) {
    return el("div", { class: "empty-state" }, el("h2", { text: title }), el("p", { class: "muted", text }), el("div", { class: "row-gap" }, actions));
  }

  // ── confidence over time ─────────────────────────────────────────────────────
  function confidenceChart(runs) {
    const W = 640;
    const H = 200;
    const pad = { l: 40, r: 16, t: 14, b: 28 };
    const colorOf = recColors(runs);
    const n = runs.length;
    const x = (i) => pad.l + (n <= 1 ? (W - pad.l - pad.r) / 2 : (i * (W - pad.l - pad.r)) / (n - 1));
    const y = (v) => pad.t + (1 - (v === null || v === undefined ? 0 : v)) * (H - pad.t - pad.b);
    const root = svg("svg", { class: "chart", viewBox: `0 0 ${W} ${H}`, role: "img",
      "aria-label": "Confidence of each run over time" });
    for (const v of [0, 0.5, 1]) {
      root.append(svg("line", { class: "grid", x1: pad.l, x2: W - pad.r, y1: y(v), y2: y(v) }));
      root.append(svg("text", { class: "axis", x: pad.l - 8, y: y(v) + 4, "text-anchor": "end" }, DF.pct(v)));
    }
    const pts = runs.map((r, i) => [x(i), y(r.confidence), r]).filter((p) => p[2].confidence !== null && p[2].confidence !== undefined);
    if (pts.length > 1) {
      root.append(svg("path", { class: "line", d: pts.map((p, i) => `${i ? "L" : "M"} ${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(" ") }));
    }
    runs.forEach((r, i) => {
      const cx = x(i);
      const cy = y(r.confidence);
      const label = `${DF.dateTime(r.started_at)} · ${r.flow_name || r.flow_id}: ${r.recommendation || "no recommendation"} at ${DF.pct(r.confidence)}${r.rehearsal ? " (rehearsal)" : ""}`;
      const g = svg("g", { class: "dot" + (r.rehearsal ? " rehearsal" : ""), style: DF.hueStyle(colorOf(r.recommendation)),
        tabindex: "0", role: "link", "aria-label": "Replay: " + label });
      g.append(svg("circle", { cx, cy, r: 7 }), svg("title", {}, label));
      const open = () => DF.go(`#/replay/${r.run_id}`);
      g.addEventListener("click", open);
      g.addEventListener("keydown", (ev) => { if (ev.key === "Enter") open(); });
      root.append(g);
      if (n <= 8 || i === 0 || i === n - 1) {
        root.append(svg("text", { class: "axis", x: cx, y: H - 8, "text-anchor": "middle" }, DF.when(r.started_at)));
      }
    });
    const legend = el("div", { class: "legend" });
    const seen = new Set();
    for (const r of runs) {
      const key = (r.recommendation || "–").trim().toLowerCase();
      if (seen.has(key)) continue;
      seen.add(key);
      legend.append(el("span", { class: "legend-item", style: DF.hueStyle(colorOf(r.recommendation)) },
        el("i"), r.recommendation || "No recommendation"));
    }
    legend.append(el("span", { class: "legend-item rehearsal" }, el("i"), "Rehearsal"));
    return el("div", { class: "chart-box" }, root, legend);
  }

  // ── side-by-side comparison of two runs ──────────────────────────────────────
  async function compare(ids, box) {
    DF.clear(box);
    box.append(el("p", { class: "muted", text: "Loading both runs…" }));
    const runs = await Promise.all(ids.map((id) => DF.api(`/api/runs/${id}`)));
    DF.clear(box);
    const cols = runs.map((d, i) => {
      const r = d.record || {};
      const colors = DF.agentColors((r.positions || []).map((p) => p.agent));
      return el("div", { class: "compare-col" },
        el("div", { class: "eyebrow", text: `Run ${i + 1} · ${DF.dateTime(r.started_at)}` }),
        el("h3", { text: (d.flow && (d.flow.name || d.flow.id)) || r.flow_id }),
        el("div", { class: "final-row" }, DF.confidenceRing(r.confidence, 52),
          el("div", {}, el("strong", { text: r.recommendation || "No recommendation" }),
            el("div", { class: "muted small", text: r.decided_by ? "Decided by " + r.decided_by : "" }))),
        el("div", { class: "kv small" },
          el("span", { text: `${r.calls} calls` }), el("span", { text: DF.money(r.cost_usd, 3) }),
          el("span", { text: DF.duration(r.duration_ms) }), d.rehearsal ? DF.badge("rehearsal", "muted") : null),
        el("div", { class: "positions" }, (r.positions || []).map((p) =>
          el("div", { class: "position" + ((r.dissent || []).some((x) => x.agent === p.agent) ? " dissent" : "") },
            DF.avatar(p.agent, colors[p.agent], "xs"), el("span", { class: "pos-agent", text: p.agent }),
            el("span", { class: "pos-rec", text: p.recommendation || "–" }), el("span", { class: "pos-conf muted", text: DF.pct(p.confidence) })))),
        DF.button("Open replay", () => DF.go(`#/replay/${ids[i]}`), "small"));
    });
    const a = runs[0].record || {};
    const b = runs[1].record || {};
    const same = a.recommendation && b.recommendation && a.recommendation.trim().toLowerCase() === b.recommendation.trim().toLowerCase();
    const delta = (b.confidence || 0) - (a.confidence || 0);
    box.append(el("div", { class: "compare-summary" },
      el("strong", { text: same ? "Same answer" : "Different answers" }),
      el("span", { class: "muted", text: ` · confidence ${delta >= 0 ? "+" : ""}${Math.round(delta * 100)} points · cost ${DF.money(a.cost_usd, 3)} vs ${DF.money(b.cost_usd, 3)}` })),
    el("div", { class: "compare" }, cols));
  }

  // ── notebook ─────────────────────────────────────────────────────────────────
  DF.views.notebook = async function notebook(root, params) {
    await DF.loadMeta();
    const { decisions } = await DF.api("/api/decisions");
    let query = "";
    let selectedKey = params && params.key ? params.key : decisions.length ? decisions[0].key : null;

    if (!decisions.length) {
      root.append(el("div", { class: "page" },
        el("div", { class: "page-head" }, el("h1", { text: "Notebook" })),
        emptyState("No decisions yet",
          "Every question you run lands here with its full conversation, so you can replay it and see how the answer changes over time.",
          [DF.button("Ask a question", () => DF.go("#/ask"), "primary"), DF.button("Browse flows", () => DF.go("#/library"))])));
      return;
    }

    const list = el("nav", { class: "nb-list", "aria-label": "Decisions" });
    const detail = el("section", { class: "nb-detail" });
    const search = el("input", { type: "search", class: "search", placeholder: "Search decisions", "aria-label": "Search decisions",
      onInput: (e) => { query = e.target.value.toLowerCase(); drawList(); } });
    root.append(el("div", { class: "notebook" },
      el("aside", { class: "nb-side" },
        el("div", { class: "nb-side-head" }, el("h1", { text: "Notebook" }), el("span", { class: "muted small", text: `${decisions.length} decision${decisions.length > 1 ? "s" : ""}` })),
        search, list),
      detail));

    function drawList() {
      DF.clear(list);
      const shown = decisions.filter((d) => !query || d.question.toLowerCase().includes(query) || (d.latest.recommendation || "").toLowerCase().includes(query));
      if (!shown.length) list.append(el("p", { class: "muted small pad", text: "Nothing matches." }));
      for (const d of shown) {
        const l = d.latest;
        list.append(el("button", {
          type: "button", class: "nb-item" + (d.key === selectedKey ? " on" : ""), "aria-current": d.key === selectedKey ? "true" : "false",
          onClick: () => { selectedKey = d.key; drawList(); drawDetail(); },
        },
          el("span", { class: "nb-q", text: d.question }),
          el("span", { class: "nb-meta" },
            el("span", { class: "nb-rec", text: l.recommendation || "no recommendation" }),
            DF.bar(l.confidence), el("span", { class: "muted", text: DF.pct(l.confidence) })),
          el("span", { class: "nb-meta muted small" }, `${d.count} run${d.count > 1 ? "s" : ""} · ${DF.when(d.last_at)}`,
            l.decision && (l.decision.status !== "proposed" || l.decision.outcome) ? DF.statusBadge(l.decision) : null)));
      }
    }

    function drawDetail() {
      DF.clear(detail);
      const d = decisions.find((x) => x.key === selectedKey);
      if (!d) { detail.append(el("p", { class: "muted pad", text: "Pick a decision." })); return; }
      const runs = d.runs; // oldest first
      const latest = d.latest;
      const real = runs.filter((r) => !r.rehearsal);
      const recs = new Set(runs.map((r) => (r.recommendation || "").trim().toLowerCase()));

      const askAgain = async () => {
        try {
          const full = await DF.api(`/api/runs/${latest.run_id}`);
          if (full.flow) DF.openRunDialog(full.flow, d.question);
        } catch (e) { DF.toast("Couldn't load that flow", "bad"); }
      };
      const tryOther = () => { DF.scratch.askQuestion = d.question; DF.go("#/ask"); };

      detail.append(el("div", { class: "nb-detail-head" },
        el("div", {}, el("div", { class: "eyebrow", text: `First asked ${DF.when(d.first_at)}` }), el("h2", { class: "nb-title", text: d.question })),
        el("div", { class: "row-gap" },
          DF.button("Ask again", askAgain, "primary small"),
          DF.button("Try another flow", tryOther, "small"))));

      const tile = (label, value, sub) => el("div", { class: "stat" }, el("span", { class: "stat-value", text: value }),
        el("span", { class: "stat-label", text: label }), sub ? el("span", { class: "stat-sub muted", text: sub }) : null);
      detail.append(el("div", { class: "tiles" },
        tile("latest answer", latest.recommendation || "–", DF.pct(latest.confidence) + " confident"),
        tile("runs", String(d.count), real.length === d.count ? "all live" : `${real.length} live, ${d.count - real.length} rehearsal`),
        tile("flows tried", String(d.flows.length), d.flows.slice(0, 3).join(", ")),
        tile("answers", String(recs.size), recs.size === 1 ? "consistent" : "the answer moved"),
        tile("spent", DF.money(d.cost_usd, 3))));

      if (runs.length > 1) {
        detail.append(el("h3", { class: "section-title", text: "Confidence over time" }), confidenceChart(runs));
      }

      const compareBox = el("div", { class: "compare-box" });
      const picked = new Set();
      const compareBtn = DF.button("Compare the two selected", () => compare([...picked], compareBox), "small", { disabled: true });
      const syncCompare = () => { compareBtn.disabled = picked.size !== 2; };
      const rows = runs.slice().reverse().map((r) => {
        const box = el("input", { type: "checkbox", "aria-label": "Select to compare",
          onChange: (e) => {
            if (e.target.checked) {
              if (picked.size >= 2) { e.target.checked = false; DF.toast("Pick two runs to compare"); return; }
              picked.add(r.run_id);
            } else picked.delete(r.run_id);
            syncCompare();
          } });
        return el("tr", {},
          el("td", {}, box),
          el("td", { class: "nowrap" }, DF.dateTime(r.started_at)),
          el("td", {}, r.flow_name || r.flow_id, r.rehearsal ? DF.badge("rehearsal", "muted") : null, r.source === "cli" ? DF.badge("cli", "muted") : null),
          el("td", {}, el("strong", { text: r.recommendation || "–" })),
          el("td", { class: "nowrap" }, DF.bar(r.confidence), " ", DF.pct(r.confidence)),
          el("td", { class: "num" }, DF.money(r.cost_usd, 3)),
          el("td", { class: "num" }, DF.duration(r.duration_ms)),
          el("td", {}, stars(r.feedback && r.feedback.rating), " ", DF.statusBadge(r.decision)),
          el("td", { class: "nowrap" }, DF.button("Replay", () => DF.go(`#/replay/${r.run_id}`), "small primary")));
      });
      detail.append(
        el("div", { class: "section-row" }, el("h3", { class: "section-title", text: "Runs" }), runs.length > 1 ? compareBtn : null),
        el("div", { class: "table-wrap" }, el("table", { class: "table" },
          el("thead", {}, el("tr", {}, ["", "When", "Flow", "Answer", "Confidence", "Cost", "Time", "Feedback", ""].map((h) => el("th", { text: h })))),
          el("tbody", {}, rows))),
        compareBox);
    }

    drawList();
    drawDetail();
  };

  // ── insights ─────────────────────────────────────────────────────────────────
  DF.views.insights = async function insights(root) {
    await DF.loadMeta();
    let includeRehearsals = false;
    const body = el("div");
    const toggle = el("label", { class: "toggle" },
      el("input", { type: "checkbox", onChange: (e) => { includeRehearsals = e.target.checked; load(); } }),
      " Include rehearsals");
    root.append(el("div", { class: "page" },
      el("div", { class: "page-head" },
        el("div", {}, el("h1", { text: "Insights" }),
          el("p", { class: "muted", text: "How your flows, models and personas perform across every saved run." })),
        toggle),
      body));

    async function load() {
      const s = await DF.api("/api/stats" + (includeRehearsals ? "" : "?real=1"));
      DF.clear(body);
      const t = s.totals;
      if (!t.runs) {
        body.append(emptyState(includeRehearsals ? "No runs yet" : "No live runs yet",
          includeRehearsals ? "Run a flow and its numbers show up here." : "Rehearsals use offline answers, so they're hidden by default. Tick “Include rehearsals” to see them, or run a flow live.",
          [DF.button("Ask a question", () => DF.go("#/ask"), "primary")]));
        return;
      }
      const tile = (label, value, sub) => el("div", { class: "stat" }, el("span", { class: "stat-value", text: value }),
        el("span", { class: "stat-label", text: label }), sub ? el("span", { class: "stat-sub muted", text: sub }) : null);
      body.append(el("div", { class: "tiles" },
        tile("runs", String(t.runs), includeRehearsals ? `${t.real_runs} live` : ""),
        tile("agent calls", String(t.calls)),
        tile("spent", DF.money(t.cost_usd, 2)),
        tile("failed calls", String(t.errors), t.calls ? DF.pct(t.errors / t.calls) + " of calls" : "")));

      const table = (title, hint, headers, rows) => el("section", { class: "insight-section" },
        el("h3", { class: "section-title", text: title }),
        hint ? el("p", { class: "muted small", text: hint }) : null,
        el("div", { class: "table-wrap" }, el("table", { class: "table" },
          el("thead", {}, el("tr", {}, headers.map((h) => el("th", { text: h })))),
          el("tbody", {}, rows))));
      const meter = (v, cls) => el("span", { class: "nowrap" }, DF.bar(v, cls), " ", DF.pct(v));
      const flowName = (id) => { const f = DF.state.meta.flows.find((x) => x.id === id); return f ? f.name : id; };

      const flows = Object.entries(s.by_flow).sort((a, b) => b[1].runs - a[1].runs);
      body.append(table("Flows", "Confidence is the final decision's. Ratings and outcomes come from what you record on each replay; partly right counts half.",
        ["Flow", "Runs", "Avg confidence", "Avg rating", "Turned out right", "Avg time", "Spent"],
        flows.map(([id, f]) => el("tr", {},
          el("td", {}, el("a", { href: `#/flow/${encodeURIComponent(id)}`, text: flowName(id) })),
          el("td", { class: "num" }, String(f.runs)),
          el("td", {}, meter(f.avg_confidence)),
          el("td", {}, stars(f.avg_rating)),
          el("td", {}, f.judged ? el("span", { class: "nowrap" }, DF.bar(f.right_rate, "good"), ` ${DF.pct(f.right_rate)} of ${f.judged}`) : el("span", { class: "muted", text: "–" })),
          el("td", { class: "num" }, DF.duration(f.avg_duration_ms)),
          el("td", { class: "num" }, DF.money(f.cost_usd, 3))))));

      const styles = Object.entries(s.by_style || {}).sort((a, b) => b[1].runs - a[1].runs);
      if (styles.length) {
        body.append(table("Decision styles", "Runs started with /decision or --style. Compare how often each way of deciding turned out right once you record outcomes.",
          ["Style", "Runs", "Accepted", "Avg confidence", "Turned out right", "Spent"],
          styles.map(([name, st]) => el("tr", {},
            el("td", { text: name }),
            el("td", { class: "num" }, String(st.runs)),
            el("td", { class: "num" }, String(st.accepted)),
            el("td", {}, meter(st.avg_confidence)),
            el("td", {}, st.judged ? el("span", { class: "nowrap" }, DF.bar(st.right_rate, "good"), ` ${DF.pct(st.right_rate)} of ${st.judged}`) : el("span", { class: "muted", text: "–" })),
            el("td", { class: "num" }, DF.money(st.cost_usd, 3))))));
      }

      const models = Object.entries(s.by_model).sort((a, b) => b[1].calls - a[1].calls);
      body.append(table("Models", "Format means the answer included the recommendation and confidence lines the flow needs.",
        ["Model", "Calls", "Avg latency", "Format", "Errors", "Tokens in / out", "Spent"],
        models.map(([alias, m]) => el("tr", {},
          el("td", {}, DF.modelLabel(alias)),
          el("td", { class: "num" }, String(m.calls)),
          el("td", { class: "num" }, DF.duration(m.avg_latency_ms)),
          el("td", {}, meter(m.format_rate, m.format_rate < 0.8 ? "warn" : "")),
          el("td", {}, meter(m.error_rate, m.error_rate > 0 ? "bad" : "")),
          el("td", { class: "num" }, `${m.input_tokens.toLocaleString()} / ${m.output_tokens.toLocaleString()}`),
          el("td", { class: "num" }, DF.money(m.cost_usd, 3))))));

      const agents = Object.entries(s.by_agent).sort((a, b) => b[1].calls - a[1].calls);
      body.append(table("Personas and agents", "Agreement is how often this voice's answer matched the final decision. Very high can mean it adds little; very low can mean useful dissent or a poor fit.",
        ["Persona or agent", "Calls", "Agreement", "Avg confidence", "Format", "Spent"],
        agents.map(([name, a]) => el("tr", {},
          el("td", {}, DF.personaName(name)),
          el("td", { class: "num" }, String(a.calls)),
          el("td", {}, meter(a.agreement_rate)),
          el("td", {}, meter(a.avg_confidence)),
          el("td", {}, meter(a.format_rate, a.format_rate < 0.8 ? "warn" : "")),
          el("td", { class: "num" }, DF.money(a.cost_usd, 3))))));
    }
    await load();
  };
})();
