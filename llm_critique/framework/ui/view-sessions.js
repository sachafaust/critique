/* Sessions: every decision grouped by the agent session that made it (Claude Code, Codex, pi,
   opencode, the app), with its status, how it turned out, what's due for review, the audit log
   and a one-click backup. */
"use strict";

(function () {
  const DF = window.DF;
  const { el } = DF;

  DF.views = DF.views || {};

  const STATUSES = ["proposed", "accepted", "revisit", "rejected", "superseded"];
  const RESULTS = ["right", "partly", "wrong"];

  DF.views.sessions = async function sessions(root) {
    await DF.loadMeta();
    const [res, audit] = await Promise.all([
      DF.api("/api/sessions"),
      DF.api("/api/audit?n=12").catch(() => ({ entries: [] })),
    ]);
    const all = res.sessions || [];
    const due = res.due || [];
    const S = { text: "", harness: "", status: "", hideRehearsals: true };

    const harnesses = [...new Set(all.map((s) => s.harness || "other"))].sort();
    const search = el("input", { type: "search", placeholder: "Search questions, decisions and sessions", "aria-label": "Search sessions",
      onInput: (e) => { S.text = e.target.value.trim().toLowerCase(); draw(); } });
    const harnessPick = el("select", { "aria-label": "Where it ran", onChange: (e) => { S.harness = e.target.value; draw(); } },
      el("option", { value: "", text: "Every harness" }),
      harnesses.map((h) => el("option", { value: h, text: h === "other" ? "Other" : DF.harnessName(h) })));
    const statusPick = el("select", { "aria-label": "Decision status", onChange: (e) => { S.status = e.target.value; draw(); } },
      el("option", { value: "", text: "Any status" }),
      STATUSES.map((st) => el("option", { value: st, text: DF.STATUS_NAMES[st] })),
      el("option", { value: "judged", text: "Has an outcome" }));
    const rehearsals = el("label", { class: "toggle small" },
      el("input", { type: "checkbox", checked: true, onChange: (e) => { S.hideRehearsals = e.target.checked; draw(); } }), " Hide rehearsals");

    const tiles = el("div", { class: "sess-tiles" });
    const dueBox = el("section", { class: "sess-due" });
    const list = el("div", { class: "sess-list" });
    const verifyNote = el("span", { class: "small muted" });

    const backup = el("a", { class: "btn", href: "/api/export", download: "", text: "Download backup" });
    const verifyBtn = DF.button("Check the audit log", checkAudit, "small");

    root.append(el("section", { class: "page sessions-page" },
      el("div", { class: "page-head" },
        el("div", {},
          el("h1", { text: "Sessions" }),
          el("p", { class: "muted", text: "Every decision, grouped by the agent session that made it. Accept or reject each one, set a date to look back, and record how it turned out; every change goes into a tamper-evident audit log." })),
        el("div", { class: "row-gap" }, backup, verifyBtn)),
      verifyNote,
      tiles,
      dueBox,
      el("div", { class: "runs-filters" }, search, harnessPick, statusPick, rehearsals),
      el("div", { class: "sess-layout" }, list, activity(audit.entries || []))));

    function runsOf(session) {
      return session.runs.filter((r) => {
        if (S.hideRehearsals && r.rehearsal) return false;
        const d = r.decision || {};
        if (S.status === "judged") { if (!d.outcome || d.outcome.result === "unknown") return false; }
        else if (S.status && (d.status || "proposed") !== S.status) return false;
        if (S.text) {
          const hay = `${r.question} ${r.recommendation || ""} ${r.flow_name || ""} ${session.label || ""} ${session.key}`.toLowerCase();
          if (!hay.includes(S.text)) return false;
        }
        return true;
      });
    }

    function drawTiles(shown) {
      DF.clear(tiles);
      const runs = shown.flatMap((s) => s.runs);
      const count = (fn) => runs.filter(fn).length;
      const judged = runs.filter((r) => r.decision && r.decision.outcome && r.decision.outcome.result !== "unknown");
      const right = judged.filter((r) => r.decision.outcome.result === "right").length;
      const partly = judged.filter((r) => r.decision.outcome.result === "partly").length;
      const tile = (value, label, tone) => el("div", { class: "sess-tile " + (tone || "") },
        el("span", { class: "stat-value", text: value }), el("span", { class: "stat-label", text: label }));
      tiles.append(
        tile(String(runs.length), runs.length === 1 ? "decision" : "decisions"),
        tile(String(count((r) => (r.decision || {}).status === "accepted")), "accepted", "good"),
        tile(String(count((r) => ((r.decision || {}).status || "proposed") === "proposed")), "waiting for your call"),
        tile(judged.length ? `${right + partly / 2}/${judged.length}` : "–", judged.length ? "turned out right (partly counts half)" : "no outcomes recorded yet", judged.length ? "accent" : ""),
        tile(String(due.length), "due for review", due.length ? "warn" : ""),
        tile(DF.money(runs.reduce((t, r) => t + (r.cost_usd || 0), 0), 2), "spent"));
    }

    function drawDue() {
      DF.clear(dueBox);
      if (!due.length) { dueBox.classList.add("is-hidden"); return; }
      dueBox.classList.remove("is-hidden");
      dueBox.append(el("h2", { text: "Time to look back" }),
        el("p", { class: "muted small", text: "These decisions reached their review date. Open one and say how it turned out." }));
      for (const r of due) {
        const d = r.decision || {};
        dueBox.append(el("a", { class: "run-row due-row", href: `#/replay/${r.run_id}` },
          el("div", { class: "run-row-main" },
            el("div", { class: "run-row-q", text: r.question }),
            el("div", { class: "small" }, el("strong", { text: r.recommendation || "No clear recommendation" })),
            d.expected_outcome ? el("div", { class: "small muted", text: "Expected: " + d.expected_outcome }) : null),
          el("div", { class: "run-row-meta small" }, DF.badge("Review by " + d.review_by, "warn")),
          el("span", { class: "run-row-go", text: "Review ▸" })));
      }
    }

    function stack(session) {
      const counts = session.statuses || {};
      const total = Object.values(counts).reduce((a, b) => a + b, 0) || 1;
      return el("div", { class: "status-stack", role: "img",
        "aria-label": STATUSES.filter((st) => counts[st]).map((st) => `${counts[st]} ${DF.STATUS_NAMES[st].toLowerCase()}`).join(", ") },
      STATUSES.filter((st) => counts[st]).map((st) =>
        el("span", { class: "stack-part " + st, title: `${counts[st]} ${DF.STATUS_NAMES[st].toLowerCase()}`,
          style: { width: ((counts[st] / total) * 100).toFixed(1) + "%" } })));
    }

    function sessionCard(session, runs) {
      const outcomes = session.outcomes || {};
      const title = session.label || (session.harness ? DF.harnessName(session.harness) + " session" : session.key.replace(/^source:/, "Runs from ") );
      return el("article", { class: "sess-card" },
        el("header", { class: "sess-head" },
          el("span", { class: "harness-mark h-" + (session.harness || "other"), text: (DF.harnessName(session.harness || "other") || "?").slice(0, 2) }),
          el("div", { class: "sess-title" },
            el("h3", { text: title }),
            el("div", { class: "muted small", text: [
              session.harness ? DF.harnessName(session.harness) : null,
              session.project ? "in " + session.project : null,
              `${session.count} run${session.count === 1 ? "" : "s"}`,
              session.rehearsals ? `${session.rehearsals} rehearsal${session.rehearsals === 1 ? "" : "s"}` : null,
              DF.money(session.cost_usd, 3),
              DF.when(session.last_at),
            ].filter(Boolean).join(" · ") })),
          el("div", { class: "sess-outcomes" },
            RESULTS.filter((k) => outcomes[k]).map((k) => DF.badge(`${outcomes[k]} ${k}`, DF.OUTCOME_TONES[k])))),
        stack(session),
        el("div", { class: "sess-runs" }, runs.map(runRow)));
    }

    function runRow(r) {
      return el("a", { class: "run-row compact", href: `#/replay/${r.run_id}` },
        DF.confidenceRing(r.confidence, 34),
        el("div", { class: "run-row-main" },
          el("div", { class: "run-row-q", text: r.question }),
          el("div", { class: "run-row-rec small" },
            el("strong", { text: r.recommendation || "No clear recommendation" }),
            r.eigenquestion ? el("span", { class: "muted", text: " · " + r.eigenquestion }) : null)),
        el("div", { class: "run-row-meta small" },
          DF.statusBadge(r.decision),
          el("span", { class: "muted", text: `${r.flow_name || r.flow_id || "flow"} · ${DF.when(r.started_at)}` }),
          r.rehearsal ? DF.badge("rehearsal", "muted") : null),
        el("span", { class: "run-row-go", text: "Replay ▸" }));
    }

    function activity(entries) {
      const box = el("aside", { class: "sess-activity" }, el("h2", { text: "Recent changes" }));
      if (!entries.length) {
        box.append(el("p", { class: "muted small", text: "Nothing yet. Saving a run, accepting a decision or recording an outcome shows up here." }));
        return box;
      }
      const ol = el("ol", { class: "audit-list" });
      for (const e of entries) {
        ol.append(el("li", {},
          el("span", { class: "muted small", text: DF.when(e.ts) + " · " }),
          el("strong", { class: "small", text: DF.auditAction(e.action) }),
          e.run_id ? el("a", { class: "small", href: `#/replay/${e.run_id}`, text: " " + (e.summary || e.run_id) })
            : el("span", { class: "small", text: " " + (e.summary || "") })));
      }
      box.append(ol, el("p", { class: "small muted", text: "From the command line: critique-flow audit" }));
      return box;
    }

    async function checkAudit() {
      DF.clear(verifyNote);
      verifyNote.append("Checking…");
      try {
        const v = await DF.api("/api/audit/verify");
        const rec = v.records || {};
        DF.clear(verifyNote);
        const ok = v.ok && !(rec.changed || []).length;
        verifyNote.className = "small " + (ok ? "good-text" : "bad-text");
        verifyNote.append(ok
          ? `Audit log intact: ${v.entries} entries chain correctly, and ${rec.checked - (rec.unhashed || 0)} of ${rec.checked} records match their fingerprints` + (rec.unhashed ? ` (${rec.unhashed} were saved before fingerprints)` : "") + "."
          : (v.ok ? `The log chains correctly, but ${rec.changed.length} record(s) changed after they were saved: ${rec.changed.join(", ")}.`
            : `The audit log was edited at line ${v.line}: ${v.problem}.`));
      } catch (e) {
        DF.clear(verifyNote);
        verifyNote.append("Couldn't check: " + e.message);
      }
    }

    function draw() {
      DF.clear(list);
      const shown = all
        .filter((s) => !S.harness || (s.harness || "other") === S.harness)
        .map((s) => ({ session: s, runs: runsOf(s) }))
        .filter((x) => x.runs.length);
      drawTiles(shown.map((x) => ({ runs: x.runs })));
      if (!all.length) {
        list.append(el("div", { class: "empty-state" },
          el("h2", { text: "No decisions yet" }),
          el("p", { class: "muted", text: "Run a flow here, or use the decision-flow skill in Claude Code, Codex, pi or opencode. Each session's decisions land here." }),
          DF.button("Ask a question", () => DF.go("#/ask"), "primary")));
        return;
      }
      if (!shown.length) {
        list.append(el("p", { class: "muted pad", text: S.hideRehearsals ? "Nothing matches. Rehearsals are hidden; untick the box to see them." : "Nothing matches." }));
        return;
      }
      for (const x of shown) list.append(sessionCard(x.session, x.runs));
    }

    drawDue();
    draw();
  };
})();
