/* Router and boot. Each view is a function (root, params) in DF.views. */
"use strict";

(function () {
  const DF = window.DF;
  const { el } = DF;

  const ROUTES = [
    [/^#\/ask$/, "ask", () => ({})],
    [/^#\/library$/, "library", () => ({})],
    [/^#\/flow\/(new|draft)$/, "editor", (m) => ({ ref: m[1] })],
    [/^#\/flow\/([A-Za-z0-9_-]+)$/, "editor", (m) => ({ ref: decodeURIComponent(m[1]) })],
    [/^#\/replay\/(run_[0-9a-f]{12})(?:\/(.+))?$/, "replay", (m) => ({ id: m[1], step: m[2] ? decodeURIComponent(m[2]) : null })],
    [/^#\/runs$/, "runs", () => ({})],
    [/^#\/sessions$/, "sessions", () => ({})],
    [/^#\/notebook$/, "notebook", () => ({})],
    [/^#\/notebook\/(.+)$/, "notebook", (m) => ({ key: decodeURIComponent(m[1]) })],
    [/^#\/insights$/, "insights", () => ({})],
  ];
  const NAV_OF = { ask: "ask", library: "library", editor: "library", replay: "runs", runs: "runs", sessions: "sessions", notebook: "notebook", insights: "insights" };

  let generation = 0;

  async function route() {
    const hash = window.location.hash || "#/ask";
    let match = null;
    for (const [re, view, params] of ROUTES) {
      const m = hash.match(re);
      if (m) { match = { view, params: params(m) }; break; }
    }
    if (!match) { window.location.replace("#/ask"); return; }
    DF.runLeave();
    const mine = ++generation;
    const root = DF.$("#view");
    DF.clear(root);
    root.className = "view-" + match.view;
    document.querySelectorAll("[data-nav]").forEach((a) => {
      const on = a.getAttribute("data-nav") === NAV_OF[match.view];
      a.classList.toggle("on", on);
      if (on) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
    });
    try {
      await DF.views[match.view](root, match.params);
    } catch (e) {
      if (mine !== generation) return;
      DF.clear(root);
      root.append(el("div", { class: "page empty-state" },
        el("h1", { text: "Something went wrong" }),
        el("p", { class: "muted", text: String(e && e.message ? e.message : e) }),
        DF.button("Reload", () => window.location.reload(), "primary")));
    }
  }

  function theme() {
    const saved = localStorage.getItem("df.theme");
    if (saved) document.documentElement.setAttribute("data-theme", saved);
    DF.$("#theme").addEventListener("click", () => {
      const current = document.documentElement.getAttribute("data-theme")
        || (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
      const next = current === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("df.theme", next);
    });
  }

  async function keyStatus() {
    try {
      const meta = await DF.loadMeta();
      const ready = meta.models.filter((m) => m.available && m.provider !== "fake").length;
      DF.$("#key-status").textContent = ready ? `${ready} live model${ready > 1 ? "s" : ""} ready` : "Offline only: add an API key to run live";
    } catch (e) { /* the view will show the error */ }
  }

  window.addEventListener("hashchange", route);
  document.addEventListener("DOMContentLoaded", () => {
    theme();
    keyStatus();
    route();
  });
})();
