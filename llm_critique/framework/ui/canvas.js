/* The flow canvas: an SVG drawing of the layout from layout.js, used by the editor (editable),
 * the replay (step states light up) and the library (mini thumbnails). */
"use strict";

(function () {
  const DF = window.DF;
  const { svg, el } = DF;

  const PRIM_HUE = {
    single: 220, sequential: 205, parallel: 170, synthesize: 270,
    debate_judge: 340, vote: 30, iterate_until: 48,
  };

  function trunc(text, max) {
    text = String(text || "");
    return text.length > max ? text.slice(0, Math.max(1, max - 1)) + "…" : text;
  }

  function textEl(attrs, text, max, full) {
    const node = svg("text", attrs, trunc(text, max));
    if (full && String(full).length > max) node.append(svg("title", {}, String(full)));
    return node;
  }

  function chip(x, y, w, name, flow, colors, opts, path, label) {
    const agent = flow.agents[name];
    const hue = colors[name];
    const known = Boolean(agent);
    const key = `${path}|${name}`;
    const active = opts.activeChips && opts.activeChips.has(key);
    const done = opts.doneChips && opts.doneChips.has(key);
    const g = svg("g", {
      class: "chip" + (known ? "" : " chip-missing") + (active ? " chip-active" : "") + (done ? " chip-done" : ""),
      style: DF.hueStyle(hue),
    });
    g.append(svg("rect", { x, y, width: w, height: DF.G.chipH - 4, rx: 6 }));
    g.append(svg("circle", { class: "chip-dot", cx: x + 11, cy: y + (DF.G.chipH - 4) / 2, r: 4.5 }));
    const left = label ? `${label} ${name}` : name;
    g.append(textEl({ class: "chip-name", x: x + 21, y: y + 15 }, left, opts.mini ? 14 : 17, left));
    if (!opts.mini && agent) {
      g.append(textEl({ class: "chip-model", x: x + w - 7, y: y + 15, "text-anchor": "end" },
        agent.model, 9, agent.model));
    }
    if (agent) {
      const who = agent.persona ? DF.personaName(agent.persona) + " · " : "";
      g.append(svg("title", {}, `${name}: ${who}${agent.model}${agent.role ? "\n" + agent.role : ""}`));
    }
    return g;
  }

  function nodeGroup(node, flow, colors, opts) {
    const { step, path, x, y, w, h } = node;
    const state = (opts.states && opts.states[path]) || "";
    const selected = opts.selected === path;
    const problem = opts.problems && opts.problems.has(path);
    const g = svg("g", {
      class: `node prim-${step.type} ${state ? "state-" + state : ""}${selected ? " selected" : ""}${problem ? " has-problem" : ""}`,
      style: DF.hueStyle(PRIM_HUE[step.type] ?? 220),
      "data-path": path,
    });
    if (!opts.mini) {
      g.setAttribute("tabindex", "0");
      g.setAttribute("role", "button");
      g.setAttribute("aria-label", `${DF.stepTitle(step.type)} step: ${DF.describeStep(step)}`);
      if (selected) g.setAttribute("aria-pressed", "true");
    }
    g.append(svg("rect", { class: "node-box", x, y, width: w, height: h, rx: 12 }));
    g.append(svg("rect", { class: "node-stripe", x, y, width: 5, height: h, rx: 2 }));
    g.append(textEl({ class: "node-title", x: x + 16, y: y + 21 }, DF.stepTitle(step.type), 24));
    const sub = subtitle(step);
    g.append(textEl({ class: "node-sub", x: x + 16, y: y + 37 }, sub, opts.mini ? 22 : 30, sub));
    if (problem) g.append(svg("circle", { class: "node-problem", cx: x + w - 14, cy: y + 16, r: 6 }));
    if (state === "active") g.append(svg("circle", { class: "node-pulse", cx: x + w - 14, cy: y + 16, r: 5 }));
    if (state === "done") g.append(textEl({ class: "node-check", x: x + w - 20, y: y + 21 }, "✓", 2));
    if (state === "error") g.append(textEl({ class: "node-check err", x: x + w - 20, y: y + 21 }, "!", 2));

    const cx = x + 10;
    const cw = w - 20;
    let cy = y + DF.G.headH;
    const a = step.args;
    if (step.type === "debate_judge") {
      const half = (cw - 6) / 2;
      const rows = Math.max((a.for || []).length, (a.against || []).length);
      (a.for || []).forEach((n, i) => g.append(chip(cx, cy + i * DF.G.chipH, half, n, flow, colors, opts, path, "+")));
      (a.against || []).forEach((n, i) => g.append(chip(cx + half + 6, cy + i * DF.G.chipH, half, n, flow, colors, opts, path, "−")));
      cy += rows * DF.G.chipH;
      if (a.judge) g.append(chip(cx, cy, cw, a.judge, flow, colors, opts, path, "⚖"));
    } else {
      const agents = DF.stepAgents(step);
      const numbered = step.type === "sequential";
      agents.forEach((n, i) => {
        const tie = step.type === "vote" && a.tie_break === n && i === agents.length - 1;
        g.append(chip(cx, cy, cw, n, flow, colors, opts, path, numbered ? `${i + 1}.` : tie ? "tie:" : ""));
        cy += DF.G.chipH;
      });
      if (!agents.length) {
        g.append(textEl({ class: "node-empty", x: cx + 4, y: cy + 15 }, "no agents yet", 30));
        cy += DF.G.chipH;
      }
      if (step.type === "vote") {
        const opt = (a.options || []).join(" · ") || "no options yet";
        const tally = opts.tallies && opts.tallies[path];
        const label = tally ? tally : opt;
        g.append(textEl({ class: "node-options", x: cx + 4, y: cy + 15 }, label, opts.mini ? 22 : 30, label));
      }
    }
    if (opts.notes && opts.notes[path]) {
      g.append(textEl({ class: "node-note", x, y: y + h + 16 }, opts.notes[path], 34, opts.notes[path]));
    }
    return g;
  }

  function subtitle(step) {
    const a = step.args;
    switch (step.type) {
      case "parallel": return `${(a.agents || []).length} in parallel`;
      case "sequential": return `${(a.agents || []).length} in turn`;
      case "vote": return `${(a.method || "majority").replace("_", " ")} vote`;
      case "debate_judge": return `for vs against · ${a.rounds || 1} round${(a.rounds || 1) > 1 ? "s" : ""}`;
      case "synthesize": return "combines into one decision";
      case "single": return "one agent";
      default: return "";
    }
  }

  function ioNode(box, kind, text, opts) {
    const g = svg("g", { class: `io io-${kind} ${opts.ioState && opts.ioState[kind] ? "state-" + opts.ioState[kind] : ""}` });
    g.append(svg("rect", { x: box.x, y: box.y, width: box.w, height: box.h, rx: box.h / 2 }));
    const title = kind === "question" ? "Question" : "Decision";
    g.append(textEl({ class: "io-title", x: box.x + box.w / 2, y: box.y + 26, "text-anchor": "middle" }, title, 20));
    if (text) {
      g.append(textEl({ class: "io-text", x: box.x + box.w / 2, y: box.y + 44, "text-anchor": "middle" }, text, 20, text));
    }
    return g;
  }

  function render(flow, opts) {
    opts = opts || {};
    const layout = DF.layoutFlow(flow);
    const colors = opts.colors || DF.agentColors(Object.keys(flow.agents));
    const root = svg("svg", {
      class: "flow-svg" + (opts.mini ? " mini" : ""),
      viewBox: `0 0 ${layout.width} ${layout.height}`,
      role: opts.mini ? "img" : "group",
      "aria-label": opts.mini ? `Shape of ${flow.name || flow.id}` : "Flow canvas",
      preserveAspectRatio: "xMidYMid meet",
    });
    if (!opts.mini) {
      root.setAttribute("width", layout.width);
      root.setAttribute("height", layout.height);
    }
    root.append(svg("defs", {},
      svg("marker", { id: "arrow", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" },
        svg("path", { class: "arrow-head", d: "M 0 0 L 10 5 L 0 10 z" }))));

    for (const f of layout.frames) {
      const state = (opts.states && opts.states[f.path]) || "";
      const selected = opts.selected === f.path;
      const g = svg("g", {
        class: `frame ${state ? "state-" + state : ""}${selected ? " selected" : ""}${opts.problems && opts.problems.has(f.path) ? " has-problem" : ""}`,
        "data-path": f.path,
      });
      if (!opts.mini) {
        g.setAttribute("tabindex", "0");
        g.setAttribute("role", "button");
        g.setAttribute("aria-label", "Repeat " + f.label);
      }
      g.append(svg("rect", { class: "frame-box", x: f.x, y: f.y, width: f.w, height: f.h, rx: 16 }));
      const round = opts.loopRounds && opts.loopRounds[f.path];
      const label = "↻ Repeat " + f.label;
      g.append(textEl({ class: "frame-label", x: f.x + 14, y: f.y + 22 }, label, Math.floor((f.w - (round ? 110 : 24)) / 6.6), label));
      if (round) g.append(textEl({ class: "frame-round", x: f.x + f.w - 14, y: f.y + 22, "text-anchor": "end" }, round, 20));
      root.append(g);
    }

    for (const e of layout.edges) {
      const dx = Math.max(16, (e.x2 - e.x1) / 2);
      const d = `M ${e.x1} ${e.y1} C ${e.x1 + dx} ${e.y1}, ${e.x2 - dx} ${e.y2}, ${e.x2 - 2} ${e.y2}`;
      root.append(svg("path", { class: "edge", d, "marker-end": "url(#arrow)" }));
    }

    root.append(ioNode(layout.question, "question", opts.question || "", opts));
    root.append(ioNode(layout.decision, "decision", opts.decision || "", opts));
    for (const node of layout.nodes) root.append(nodeGroup(node, flow, colors, opts));

    if (opts.editable) {
      // "+" handles: insert a step before the edge's target (or at the end of a list).
      const handles = [];
      layout.edges.forEach((e) => {
        handles.push({ x: e.mid.x, y: e.mid.y, before: e.toPath });
      });
      for (const f of layout.frames) {
        handles.push({ x: f.x + f.w - 18, y: f.y + f.h - 16, inside: f.path });
      }
      for (const h of handles) {
        const g = svg("g", { class: "insert", tabindex: "0", role: "button",
          "aria-label": h.inside ? "Add a step inside this loop" : "Add a step here" });
        g.append(svg("circle", { cx: h.x, cy: h.y, r: 11 }));
        g.append(svg("text", { x: h.x, y: h.y + 4.5, "text-anchor": "middle" }, "+"));
        const fire = (ev) => { ev.stopPropagation(); opts.onInsert && opts.onInsert(h, g); };
        g.addEventListener("click", fire);
        g.addEventListener("keydown", (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); fire(ev); } });
        root.append(g);
      }
    }

    if (!opts.mini) {
      root.querySelectorAll("[data-path]").forEach((g) => {
        const path = g.getAttribute("data-path");
        g.addEventListener("click", (ev) => { ev.stopPropagation(); opts.onSelect && opts.onSelect(path); });
        g.addEventListener("keydown", (ev) => {
          if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); opts.onSelect && opts.onSelect(path); }
          else if ((ev.key === "Delete" || ev.key === "Backspace") && opts.onDelete) { ev.preventDefault(); opts.onDelete(path); }
          else if (ev.altKey && (ev.key === "ArrowLeft" || ev.key === "ArrowRight") && opts.onMove) {
            ev.preventDefault(); opts.onMove(path, ev.key === "ArrowLeft" ? -1 : 1);
          }
        });
      });
      root.addEventListener("click", () => opts.onSelect && opts.onSelect(null));
    }
    return { svg: root, layout };
  }

  // A pannable, zoomable viewport around a rendered canvas. `view` keeps zoom across re-renders.
  function viewport(rendered, view) {
    view = view || {};
    const frame = el("div", { class: "canvas-frame" });
    const stage = el("div", { class: "canvas-stage" }, rendered.svg);
    frame.append(stage);
    const apply = () => {
      stage.style.transform = `translate(${view.x || 0}px, ${view.y || 0}px) scale(${view.k || 1})`;
    };
    const fit = () => {
      const W = frame.clientWidth || 900;
      const H = frame.clientHeight || 420;
      const k = Math.min(1.15, (W - 24) / rendered.layout.width, (H - 24) / rendered.layout.height);
      view.k = Math.max(0.3, k);
      view.x = (W - rendered.layout.width * view.k) / 2;
      view.y = (H - rendered.layout.height * view.k) / 2;
      view.fitted = true;
      apply();
    };
    const zoom = (factor, cx, cy) => {
      const k = Math.max(0.25, Math.min(2.5, (view.k || 1) * factor));
      const px = cx === undefined ? (frame.clientWidth || 0) / 2 : cx;
      const py = cy === undefined ? (frame.clientHeight || 0) / 2 : cy;
      view.x = px - ((px - (view.x || 0)) * k) / (view.k || 1);
      view.y = py - ((py - (view.y || 0)) * k) / (view.k || 1);
      view.k = k;
      apply();
    };
    frame.addEventListener("wheel", (ev) => {
      ev.preventDefault();
      const rect = frame.getBoundingClientRect();
      if (ev.ctrlKey || ev.metaKey) zoom(ev.deltaY < 0 ? 1.1 : 1 / 1.1, ev.clientX - rect.left, ev.clientY - rect.top);
      else { view.x = (view.x || 0) - ev.deltaX; view.y = (view.y || 0) - ev.deltaY; apply(); }
    }, { passive: false });
    let drag = null;
    frame.addEventListener("pointerdown", (ev) => {
      if (ev.target.closest && ev.target.closest(".node, .frame, .insert")) return;
      drag = { x: ev.clientX, y: ev.clientY, vx: view.x || 0, vy: view.y || 0 };
      frame.classList.add("panning");
    });
    window.addEventListener("pointermove", (ev) => {
      if (!drag) return;
      view.x = drag.vx + ev.clientX - drag.x;
      view.y = drag.vy + ev.clientY - drag.y;
      apply();
    });
    window.addEventListener("pointerup", () => { drag = null; frame.classList.remove("panning"); });
    const tools = el("div", { class: "canvas-tools" },
      DF.button("−", () => zoom(1 / 1.2), "icon", { "aria-label": "Zoom out" }),
      DF.button("Fit", fit, "icon small"),
      DF.button("+", () => zoom(1.2), "icon", { "aria-label": "Zoom in" }));
    frame.append(tools);
    if (view.fitted) apply();
    else requestAnimationFrame(fit);
    return { frame, fit, view };
  }

  DF.renderCanvas = render;
  DF.canvasViewport = viewport;

  // Library thumbnail.
  DF.miniCanvas = function miniCanvas(raw) {
    try {
      const flow = DF.fromRaw(raw);
      return render(flow, { mini: true }).svg;
    } catch (e) {
      return el("div", { class: "mini-empty", text: "Can't draw this flow" });
    }
  };
})();
