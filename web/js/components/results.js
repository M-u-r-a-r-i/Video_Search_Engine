import { h, fmt } from "../dom.js";

export function renderResults(container, data, seek, id) {
  const items = data.results;
  const shown = data.visual || [];
  if (!items.length && !shown.length) {
    container.replaceChildren(h("p", { class: "banner" },
      `Nothing in this lecture matches “${data.query}”. Try different words.`));
    return;
  }
  const nodes = [];
  if (items.length && !items.some((r) => r.strong) && !shown.some((r) => r.strong)) {
    nodes.push(h("p", { class: "banner" }, "No strong match. These are the closest moments; check them or rephrase."));
  }
  if (items.length) {
    nodes.push(h("p", { class: "results-head" }, data.topic ? "Where this is covered" : "Best answers"));
  }
  const list = h("ul", { class: "results" });
  items.forEach((r) => {
    const label = !data.topic
      ? (r.strong ? "Answer" : "Possible answer")
      : r.kind === "explained"
        ? `Explained here · ${fmt(r.start)} – ${fmt(r.end)}`
        : "Mentioned";
    const btn = h("button", { class: "result", type: "button",
                              "aria-label": `Play from ${fmt(r.jump_time)}: ${label}` },
      h("span", { class: "result-time" }, `▶ ${fmt(r.jump_time)}`),
      h("span", { class: "result-body" },
        h("span", { class: "result-label" }, label, !r.strong && h("span", { class: "weak" }, "· weak match")),
        highlighted(r.text, r.sentence)),
    );
    btn.addEventListener("click", () => seek(r.jump_time, btn));
    list.append(h("li", {}, btn));
  });
  if (items.length) nodes.push(list);

  if (shown.length) {
    nodes.push(h("p", { class: "results-head" }, "Shown on screen"));
    const vlist = h("ul", { class: "results" });
    shown.forEach((r) => {
      const label = r.source === "text" ? "Written on screen" : "In the picture";
      const btn = h("button", { class: "result result-visual", type: "button",
                                "aria-label": `Play from ${fmt(r.jump_time)}: ${label}` },
        h("img", { class: "frame-thumb", src: `/api/videos/${id}/frames/${r.frame}.jpg`, alt: "", loading: "lazy" }),
        h("span", { class: "result-body" },
          h("span", { class: "result-time" }, `▶ ${fmt(r.jump_time)}`),
          h("span", { class: "result-label" }, label, !r.strong && h("span", { class: "weak" }, "· weak match")),
          r.text && h("p", { class: "result-text" }, h("mark", {}, r.text))),
      );
      btn.addEventListener("click", () => seek(r.jump_time, btn));
      vlist.append(h("li", {}, btn));
    });
    nodes.push(vlist);
  }
  container.replaceChildren(...nodes);
}

function highlighted(text, sentence) {
  const p = h("p", { class: "result-text" });
  const i = sentence ? text.indexOf(sentence) : -1;
  if (i < 0) { p.append(sentence || text); return p; }
  // Keep the matched sentence visible in the clamped excerpt: trim long lead-ins.
  const before = i > 90 ? "… " + text.slice(text.lastIndexOf(" ", i - 60) + 1, i) : text.slice(0, i);
  p.append(before, h("mark", {}, sentence), text.slice(i + sentence.length));
  return p;
}

export function processingBox(v) {
  if (v.status === "error") {
    return h("div", { class: "status-box" }, h("h2", {}, "Processing failed"),
      h("p", {}, v.error || "Unknown error."), h("a", { href: "#/" }, "Back to your lectures"));
  }
  const pct = v.stage === "Transcribing speech" ? ` · ${Math.round(v.progress * 100)}%` : "";
  return h("div", { class: "status-box" },
    h("h2", {}, v.name),
    h("p", {}, h("span", { class: "spinner" }), `  ${v.status === "queued" ? "Waiting in queue" : v.stage}${pct}`),
    h("div", { class: "progress" + (pct ? "" : " indeterminate") },
      h("div", { style: `width:${(v.progress || 0) * 100}%` })),
    h("p", { class: "muted" }, "This page will open the lecture as soon as it is ready."),
  );
}

