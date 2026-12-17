/* Flow model and canvas layout. No DOM here: pure functions over the flow, so they can be
 * reused by the editor, the replay, the library thumbnails and the tests. */
"use strict";

(function () {
  const DF = window.DF;

  // ── flow model: internal steps are {type, args}; raw YAML steps are {type: args} ──
  function prims() { return DF.state.primitives; }

  function blankArgs(type) {
    const args = {};
    for (const field of prims()[type].fields) {
      if (field.kind === "agents" || field.kind === "options" || field.kind === "steps") args[field.name] = [];
      else if (field.kind === "until") args[field.name] = { agents: [], field: "confidence", aggregate: "mean", gte: 0.8 };
      else if (field.default !== undefined && field.default !== null) args[field.name] = field.default;
      else args[field.name] = "";
    }
    return args;
  }

  function fromRawSteps(rawSteps) {
    return (rawSteps || []).map((raw) => {
      const type = Object.keys(raw || {})[0];
      const primitive = prims()[type];
      let value = raw ? raw[type] : null;
      if (!primitive) return { type: "single", args: { agent: "", instruction: "" } };
      if (value === null || typeof value !== "object" || Array.isArray(value)) {
        value = { [primitive.shorthand]: value };
      }
      const args = Object.assign(blankArgs(type), JSON.parse(JSON.stringify(value)));
      if (primitive.nests_steps) args.do = fromRawSteps(value.do || []);
      return { type, args };
    });
  }

  function toRawSteps(steps) {
    return steps.map(({ type, args }) => {
      const out = {};
      for (const field of prims()[type].fields) {
        let value = args[field.name];
        if (field.kind === "steps") value = toRawSteps(value || []);
        if (value === "" || value === null || value === undefined) continue;
        if (Array.isArray(value) && value.length === 0 && !field.required) continue;
        if (!field.required && field.kind !== "int" && field.default !== undefined && value === field.default) continue;
        out[field.name] = value;
      }
      const shorthand = prims()[type].shorthand;
      const keys = Object.keys(out);
      if (shorthand && keys.length === 1 && keys[0] === shorthand) return { [type]: out[shorthand] };
      return { [type]: out };
    });
  }

  function fromRaw(raw) {
    raw = raw || {};
    const agents = {};
    for (const [name, agent] of Object.entries(raw.agents || {})) {
      agents[name] = {
        persona: (agent && agent.persona) || "",
        model: (agent && agent.model) || "fake",
        role: (agent && agent.role) || "",
        temperature: agent && agent.temperature !== undefined ? agent.temperature : "",
        max_tokens: agent && agent.max_tokens !== undefined ? agent.max_tokens : "",
        frame: Boolean(agent && agent.frame),
      };
    }
    return {
      id: raw.id || "my-flow",
      name: raw.name || "",
      description: raw.description || "",
      use_when: raw.use_when || "",
      tags: Array.isArray(raw.tags) ? raw.tags.slice() : [],
      agents,
      steps: fromRawSteps(raw.steps || []),
      stop: {
        max_cost_usd: (raw.stop && raw.stop.max_cost_usd) || 1.0,
        max_calls: (raw.stop && raw.stop.max_calls) || 50,
      },
    };
  }

  function toRaw(flow) {
    const agents = {};
    for (const [name, agent] of Object.entries(flow.agents)) {
      const out = {};
      if (agent.persona) out.persona = agent.persona;
      out.model = agent.model;
      if (agent.role) out.role = agent.role;
      if (agent.temperature !== "" && agent.temperature !== undefined && agent.temperature !== null) out.temperature = Number(agent.temperature);
      if (agent.max_tokens !== "" && agent.max_tokens !== undefined && agent.max_tokens !== null) out.max_tokens = Number(agent.max_tokens);
      if (agent.frame) out.frame = true;
      agents[name] = out;
    }
    const raw = { id: flow.id, name: flow.name };
    if (flow.description) raw.description = flow.description;
    if (flow.use_when) raw.use_when = flow.use_when;
    if (flow.tags && flow.tags.length) raw.tags = flow.tags;
    raw.agents = agents;
    raw.steps = toRawSteps(flow.steps);
    raw.stop = { max_cost_usd: Number(flow.stop.max_cost_usd), max_calls: Number(flow.stop.max_calls) };
    return raw;
  }

  // Every agent a step mentions, in display order.
  function stepAgents(step) {
    const a = step.args;
    switch (step.type) {
      case "single":
      case "synthesize":
        return a.agent ? [a.agent] : [];
      case "sequential":
      case "parallel":
        return (a.agents || []).slice();
      case "debate_judge":
        return [...(a.for || []), ...(a.against || []), ...(a.judge ? [a.judge] : [])];
      case "vote":
        return [...(a.agents || []), ...(a.tie_break ? [a.tie_break] : [])];
      case "peer_review":
        return (a.agents || []).slice();
      case "iterate_until":
        return [];
      default: {
        const out = [];
        for (const field of (prims()[step.type] || { fields: [] }).fields) {
          const v = a[field.name];
          if (field.kind === "agent" && v) out.push(v);
          if (field.kind === "agents") out.push(...(v || []));
        }
        return out;
      }
    }
  }

  const TITLES = {
    single: "Single",
    sequential: "Pipeline",
    parallel: "Panel",
    synthesize: "Synthesize",
    debate_judge: "Debate",
    vote: "Vote",
    peer_review: "Peer review",
    iterate_until: "Repeat",
  };
  const stepTitle = (type) => TITLES[type] || DF.titleCase(type);

  function untilText(args) {
    const u = args.until || {};
    const who = (u.agents || []).join(", ") || "…";
    const agg = (u.agents || []).length > 1 ? `${u.aggregate || "mean"} ` : "";
    return `up to ${args.max || 3}× until ${who} ${agg}${u.field || "confidence"} ≥ ${u.gte ?? 0.8}`;
  }

  // One plain sentence per step, for the inspector, the library and replay headers.
  function describeStep(step) {
    const a = step.args;
    const list = (xs) => (xs && xs.length ? xs.join(", ") : "nobody yet");
    switch (step.type) {
      case "single": return `${a.agent || "An agent"} answers, seeing everything so far.`;
      case "synthesize": return `${a.agent || "An agent"} combines everything into one decision.`;
      case "sequential": return `${list(a.agents)} answer in turn, each building on the last.`;
      case "parallel": return `${list(a.agents)} answer independently, at the same time.`;
      case "debate_judge":
        return `${list(a.for)} argue for, ${list(a.against)} against` +
          (a.rounds > 1 ? ` for ${a.rounds} rounds` : "") + `; ${a.judge || "a judge"} decides.`;
      case "vote":
        return `${list(a.agents)} vote on ${(a.options || []).join(" · ") || "options"} (${(a.method || "majority").replace("_", " ")})` +
          (a.tie_break ? `; ${a.tie_break} breaks ties.` : ".");
      case "peer_review": {
        const whose = (a.of || []).length ? `the answers of ${list(a.of)}` : "each other's answers";
        return `${list(a.agents)} review ${whose} without knowing who wrote which, and rank them.`;
      }
      case "iterate_until": return `Repeat the steps inside ${untilText(a)}.`;
      default: return prims()[step.type] ? prims()[step.type].description : step.type;
    }
  }

  // What the agents in a step can read when they answer: the "context lens" on the canvas.
  function seesText(step, isFirst) {
    switch (step.type) {
      case "parallel": return isFirst ? "each sees only the question" : "see what came before, not each other";
      case "sequential": return "each reads the ones before it";
      case "single": return isFirst ? "sees only the question" : "reads everything so far";
      case "synthesize": return "reads every answer and review";
      case "vote": return "read everything, then vote";
      case "debate_judge": return "sides answer each other; judge reads all";
      case "peer_review": return "read the answers with names hidden";
      default: return "";
    }
  }

  // Engine step paths: steps[0], steps[1].iterate_until.do[0] …
  function walk(steps, prefix, fn, depth) {
    steps.forEach((step, i) => {
      const path = `${prefix}[${i}]`;
      fn(step, path, depth || 0);
      if (step.type === "iterate_until") walk(step.args.do || [], `${path}.iterate_until.do`, fn, (depth || 0) + 1);
    });
  }

  function findStep(steps, path) {
    let found = null;
    walk(steps, "steps", (step, p) => { if (p === path) found = step; });
    return found;
  }

  // Returns {list, index} so a step can be moved, removed or have a sibling inserted.
  function locate(flow, path) {
    const m = path.match(/^(.*)\[(\d+)\]$/);
    if (!m) return null;
    const parentPath = m[1];
    const index = Number(m[2]);
    if (parentPath === "steps") return { list: flow.steps, index };
    const loopPath = parentPath.replace(/\.iterate_until\.do$/, "");
    const loop = findStep(flow.steps, loopPath);
    return loop ? { list: loop.args.do, index } : null;
  }

  // ── layout: left to right, loops as frames ──────────────────────────────────
  const G = {
    nodeW: 196,
    headH: 46,
    chipH: 26,
    pad: 12,
    gapX: 56,
    frameHead: 34,
    framePad: 18,
    ioW: 150,
    ioH: 64,
    footH: 18,
  };

  function stepSize(step) {
    const agents = stepAgents(step);
    let rows = agents.length;
    if (step.type === "debate_judge") rows = Math.max((step.args.for || []).length, (step.args.against || []).length) + 1;
    if (step.type === "vote") rows += 1; // options row
    rows = Math.max(1, rows);
    const w = step.type === "debate_judge" ? G.nodeW + 70 : G.nodeW;
    return { w, h: G.headH + rows * G.chipH + G.pad + G.footH };
  }

  // Lay out a list of steps starting at x; returns {items, width, height}.
  function layoutList(steps, prefix) {
    const items = [];
    let x = 0;
    let height = 0;
    steps.forEach((step, i) => {
      const path = `${prefix}[${i}]`;
      if (step.type === "iterate_until") {
        const inner = layoutList(step.args.do || [], `${path}.iterate_until.do`);
        const w = Math.max(inner.width, G.nodeW) + G.framePad * 2;
        const h = inner.height + G.frameHead + G.framePad * 2;
        items.push({ kind: "loop", step, path, x, w, h, inner });
        x += w + G.gapX;
        height = Math.max(height, h);
      } else {
        const size = stepSize(step);
        items.push({ kind: "step", step, path, x, w: size.w, h: size.h });
        x += size.w + G.gapX;
        height = Math.max(height, size.h);
      }
    });
    return { items, width: Math.max(0, x - G.gapX), height: Math.max(height, G.ioH) };
  }

  // Flatten into absolute boxes, centring each box on the list's middle line.
  function place(list, ox, midY, nodes, frames) {
    for (const item of list.items) {
      const y = midY - item.h / 2;
      if (item.kind === "loop") {
        frames.push({ path: item.path, step: item.step, x: ox + item.x, y, w: item.w, h: item.h, label: untilText(item.step.args) });
        const innerMid = y + G.frameHead + G.framePad + item.inner.height / 2;
        const innerX = ox + item.x + G.framePad + Math.max(0, (item.w - G.framePad * 2 - item.inner.width) / 2);
        place(item.inner, innerX, innerMid, nodes, frames);
      } else {
        nodes.push({ path: item.path, step: item.step, x: ox + item.x, y, w: item.w, h: item.h });
      }
    }
  }

  function layoutFlow(flow) {
    const body = layoutList(flow.steps, "steps");
    const margin = 28;
    const height = body.height + margin * 2;
    const midY = height / 2;
    const nodes = [];
    const frames = [];
    const question = { kind: "question", x: margin, y: midY - G.ioH / 2, w: G.ioW, h: G.ioH };
    const bodyX = margin + G.ioW + G.gapX;
    place(body, bodyX, midY, nodes, frames);
    const endX = bodyX + body.width + (body.items.length ? G.gapX : 0);
    const decision = { kind: "decision", x: endX, y: midY - G.ioH / 2, w: G.ioW, h: G.ioH };

    // Edges join consecutive top-level items; inside a frame they join consecutive children.
    const edges = [];
    const boxOf = (item, ox, mid) => ({ x: ox + item.x, y: mid - item.h / 2, w: item.w, h: item.h });
    function chain(list, ox, mid, first, last) {
      let prev = first;
      for (const item of list.items) {
        const box = boxOf(item, ox, mid);
        if (prev) edges.push(edge(prev, box, item.path));
        if (item.kind === "loop") {
          const innerMid = box.y + G.frameHead + G.framePad + item.inner.height / 2;
          const innerX = box.x + G.framePad + Math.max(0, (item.w - G.framePad * 2 - item.inner.width) / 2);
          chain(item.inner, innerX, innerMid, null, null);
        }
        prev = Object.assign(box, { path: item.path });
      }
      if (prev && last) edges.push(edge(prev, last, null));
      if (!list.items.length && first && last) edges.push(edge(first, last, null));
    }
    chain(body, bodyX, midY, question, decision);

    return {
      nodes, frames, edges, question, decision,
      width: decision.x + decision.w + margin,
      height,
    };
  }

  function edge(a, b, toPath) {
    const x1 = a.x + a.w;
    const y1 = a.y + a.h / 2;
    const x2 = b.x;
    const y2 = b.y + b.h / 2;
    return { x1, y1, x2, y2, toPath, mid: { x: (x1 + x2) / 2, y: (y1 + y2) / 2 } };
  }

  Object.assign(DF, {
    G, blankArgs, fromRawSteps, toRawSteps, fromRaw, toRaw, stepAgents, stepTitle,
    describeStep, untilText, seesText, walk, findStep, locate, layoutFlow,
  });
})();
