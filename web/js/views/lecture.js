import { h, fmt, toast } from "../dom.js";
import { api } from "../api.js";
import { app, viewToken, parseHash, setHashParams, setSearchQuery, refreshRoute } from "../navigation.js";
import { renderResults, processingBox } from "../components/results.js";

const EXAMPLES = ["Try a topic: “recursion”", "Or a question: “why does it converge?”"];

export async function renderLecture(id, params, token) {
  const back = h("a", { class: "back", href: "#/" }, "← All lectures");
  let video;
  try {
    video = await api(`/api/videos/${id}`);
  } catch (err) {
    if (token !== viewToken) return;
    app.append(back, h("div", { class: "status-box" }, h("h2", {}, "Lecture not found"),
      h("p", {}, "It may have been removed."), h("a", { href: "#/" }, "Back to your lectures")));
    return;
  }
  if (token !== viewToken) return;

  if (video.status !== "ready") {
    app.append(back, processingBox(video));
    if (video.status !== "error") setTimeout(() => token === viewToken && refreshRoute(), 1500);
    return;
  }

  const searchable = video.has_speech || video.visual === "on";
  const player = h("video", { class: "player", controls: true, preload: "metadata",
                              src: `/api/videos/${id}/file` });
  const input = h("input", { class: "search-input", type: "search", name: "q", autocomplete: "off",
    placeholder: "Search this lecture…", "aria-label": "Search this lecture",
    disabled: !searchable });
  const button = h("button", { class: "search-btn", type: "submit", disabled: !searchable }, "Search");
  const form = h("form", { class: "search-form", role: "search" }, input, button);
  const results = h("div", { "aria-live": "polite" });
  const visualBar = h("div", { class: "visual-bar", "aria-live": "polite" });

  app.append(back, h("div", { class: "lecture" },
    h("div", { class: "player-col" },
      player,
      h("h1", { class: "lecture-title" }, video.name),
      h("p", { class: "lecture-meta" }, `${fmt(video.duration)} long`)),
    h("div", {},
      form,
      video.has_speech
        ? h("p", { class: "hint" }, "Search a topic to find where it is explained, or ask a question to jump to the answer. Press ",
            h("kbd", {}, "/"), " to search.")
        : h("p", { class: "banner" }, video.visual === "on"
            ? "No speech was detected, so only what is shown on screen is searched."
            : "No speech was detected in this video. Turn on slide & visual search below to search what is shown."),
      visualBar,
      results),
  ));

  // ---- opt-in visual search for this lecture
  const renderVisualBar = (v) => {
    if (v.visual === "on") {
      visualBar.replaceChildren(h("p", { class: "visual-on" }, "✓ Also searching slides & visuals"));
    } else if (v.visual === "processing") {
      const pct = v.visual_stage === "Reading slides and on-screen text" || v.visual_stage === "Understanding images"
        ? ` · ${Math.round((v.visual_progress || 0) * 100)}%` : "";
      visualBar.replaceChildren(h("div", { class: "visual-box" },
        h("p", {}, h("span", { class: "spinner" }), `  Adding slide & visual search: ${v.visual_stage || "starting"}${pct}`),
        h("div", { class: "progress" + (pct ? "" : " indeterminate") },
          h("div", { style: `width:${(v.visual_progress || 0) * 100}%` })),
        h("p", { class: "muted" }, "Speech search already works while this runs.")));
    } else {
      const enable = h("button", { class: "btn-secondary", type: "button" },
        v.visual === "error" ? "Try again" : "Also search slides & visuals");
      enable.addEventListener("click", async () => {
        enable.disabled = true;
        try { renderVisualBar(await api(`/api/videos/${id}/visual`, { method: "POST" })); pollVisual(); }
        catch (err) { toast(err.message, true); enable.disabled = false; }
      });
      visualBar.replaceChildren(h("div", { class: "visual-box" },
        v.visual === "error"
          ? h("p", { class: "card-error" }, `Slide & visual search failed: ${v.visual_error}`)
          : h("p", { class: "muted" }, "Only speech is searched. Add on-screen text and pictures for slide-heavy lectures (takes a few minutes)."),
        enable));
    }
  };
  const pollVisual = () => setTimeout(async () => {
    if (token !== viewToken) return;
    try {
      const v = await api(`/api/videos/${id}`);
      if (token !== viewToken) return;
      if (v.visual === "on" && !searchable) { refreshRoute(); return; }     // search box becomes usable
      renderVisualBar(v);
      if (v.visual === "processing") pollVisual();
      else if (v.visual === "on") {
        toast("Slide & visual search is ready.");
        if (input.value.trim()) run(input.value, { preserveTime: true });
      }
    } catch { pollVisual(); }
  }, 2000);
  renderVisualBar(video);
  if (video.visual === "processing") pollVisual();

  const seek = (t, el) => {
    player.currentTime = t;
    player.play().catch(() => { /* autoplay may be blocked until the user interacts */ });
    results.querySelectorAll(".result.active").forEach((r) => r.classList.remove("active"));
    el?.classList.add("active");
    const p = parseHash().params; p.set("t", Math.floor(t)); setHashParams(`/v/${id}`, p);
  };

  let searchRequest = 0;
  const run = async (q, options = {}) => {
    q = q.trim();
    if (!q) return;
    const request = ++searchRequest;
    input.value = q;
    button.disabled = true;
    results.replaceChildren(h("p", { class: "muted" }, h("span", { class: "spinner" }), "  Searching…"));
    setSearchQuery(`/v/${id}`, q, options);
    try {
      const data = await api(`/api/videos/${id}/search?q=${encodeURIComponent(q)}`);
      if (token !== viewToken || request !== searchRequest) return;
      renderResults(results, data, seek, id);
    } catch (err) {
      if (token !== viewToken || request !== searchRequest) return;
      results.replaceChildren(h("p", { class: "banner" }, `Search failed: ${err.message}`));
    } finally {
      if (token === viewToken && request === searchRequest) button.disabled = false;
    }
  };

  form.addEventListener("submit", (e) => { e.preventDefault(); run(input.value); });
  if (searchable) {
    results.append(h("div", { class: "chips" }, ...EXAMPLES.map((ex) => h("span", { class: "chip muted" }, ex))));
  }

  const startAt = parseFloat(params.get("t"));
  if (!Number.isNaN(startAt)) {
    player.addEventListener("loadedmetadata", () => { player.currentTime = startAt; }, { once: true });
  }
  if (params.get("q")) run(params.get("q"), { preserveTime: true });
  else if (searchable) input.focus();
}

