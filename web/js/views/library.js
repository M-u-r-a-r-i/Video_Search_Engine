import { h, fmt, toast } from "../dom.js";
import { api } from "../api.js";
import { app, viewToken, parseHash } from "../navigation.js";
import { visualPref, setVisualPref } from "../preferences.js";

const uploads = new Map();
let libraryPoll;

export function renderHome(token) {
  const input = h("input", { type: "file", accept: "video/*,.mkv,.avi,.mov", multiple: true, hidden: true });
  const drop = h("div", { class: "dropzone", tabindex: "0", role: "button",
                          "aria-label": "Upload lecture videos" },
    h("div", { class: "dropzone-icon", "aria-hidden": "true" }, "+"),
    h("strong", {}, "Drop lecture videos here"),
    h("span", {}, "or click to choose · MP4, MKV, WebM, MOV, AVI · any length"),
    input,
  );
  drop.addEventListener("click", () => input.click());
  drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("dragging"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("dragging"));
  drop.addEventListener("drop", (e) => {
    e.preventDefault(); drop.classList.remove("dragging");
    startUploads([...e.dataTransfer.files], token);
  });
  input.addEventListener("change", () => { startUploads([...input.files], token); input.value = ""; });

  const toggle = h("input", { type: "checkbox", id: "opt-visual", checked: visualPref() });
  toggle.addEventListener("change", () => setVisualPref(toggle.checked));
  const option = h("label", { class: "option", for: "opt-visual" }, toggle,
    h("span", {},
      h("strong", {}, "Also search slides & visuals"),
      h("span", { class: "option-help" },
        "Reads text on slides and the board, and matches pictures. Takes longer to process; "
        + "turn it on for slide-heavy lectures. You can also enable it later per lecture.")));

  const list = h("div", { class: "library", "aria-live": "polite" });
  const count = h("span");
  app.append(
    h("section", { class: "hero" },
      h("h1", {}, "Search inside your lectures. ", h("em", {}, "Jump to the exact second.")),
      h("p", {}, "Upload a recording, then ask things like “when is backpropagation explained?” "
               + "VideoRAG finds the moment and plays it."),
    ),
    drop,
    option,
    h("div", { class: "section-head" }, h("h2", {}, "Your lectures"), count),
    list,
  );
  refreshLibrary(list, count, token);
}

async function refreshLibrary(list, count, token) {
  if (token !== viewToken) return;
  let videos = [];
  try {
    videos = await api("/api/videos");
  } catch (err) {
    toast(`Could not load your lectures: ${err.message}`, true);
  }
  if (token !== viewToken) return;

  const cards = [];
  for (const [, up] of uploads) cards.push(uploadCard(up));
  for (const v of videos) cards.push(videoCard(v, () => refreshLibrary(list, count, token)));
  list.replaceChildren(...(cards.length ? cards
    : [h("p", { class: "empty" }, "No lectures yet. Drop one above to get started.")]));
  const ready = videos.filter((v) => v.status === "ready").length;
  count.textContent = videos.length ? `${ready} ready to search` : "";

  const busy = uploads.size || videos.some((v) => v.status === "queued" || v.status === "processing"
                                                  || v.visual === "processing");
  clearTimeout(libraryPoll);   // fast while something is processing, slow otherwise (other tabs may upload)
  libraryPoll = setTimeout(() => refreshLibrary(list, count, token), busy ? 1500 : 5000);
}

function uploadCard(up) {
  return h("div", { class: "card" },
    h("div", { class: "card-title" }, up.name),
    h("div", { class: "card-meta" }, h("span", { class: "pill working" }, "Uploading"),
      `${Math.round(up.progress * 100)}%`),
    h("div", { class: "progress" }, h("div", { style: `width:${up.progress * 100}%` })),
  );
}

function videoCard(v, onChange) {
  const del = h("button", { class: "card-delete", title: "Remove lecture", "aria-label": `Remove ${v.name}` }, "×");
  del.addEventListener("click", async (e) => {
    e.preventDefault(); e.stopPropagation();
    if (!confirm(`Remove “${v.name}” and its search index?`)) return;
    try { await api(`/api/videos/${v.id}`, { method: "DELETE" }); onChange(); }
    catch (err) { toast(err.message, true); }
  });

  if (v.status === "ready") {
    return h("a", { class: "card", href: `#/v/${v.id}` },
      h("div", { class: "card-title" }, v.name), del,
      h("div", { class: "card-meta" },
        h("span", { class: "pill ready" }, v.has_speech ? "Ready" : "No speech found"),
        v.visual === "on" && h("span", { class: "pill" }, "Slides & visuals"),
        v.visual === "processing" && h("span", { class: "pill working" }, "Adding visuals…"),
        fmt(v.duration)),
    );
  }
  if (v.status === "error") {
    return h("div", { class: "card" },
      h("div", { class: "card-title" }, v.name), del,
      h("div", { class: "card-meta" }, h("span", { class: "pill error" }, "Failed")),
      h("div", { class: "card-error" }, v.error),
    );
  }
  const transcribing = v.status === "processing" && v.stage === "Transcribing speech";
  return h("div", { class: "card" },
    h("div", { class: "card-title" }, v.name),
    h("div", { class: "card-meta" }, h("span", { class: "pill working" },
      v.status === "queued" ? "Queued" : "Processing"),
      v.stage + (transcribing ? ` · ${Math.round(v.progress * 100)}%` : "")),
    h("div", { class: "progress" + (transcribing ? "" : " indeterminate") },
      h("div", { style: `width:${(v.progress || 0) * 100}%` })),
  );
}

function startUploads(files, token) {
  for (const file of files) uploadFile(file, token);
}

function uploadFile(file, token) {
  const key = crypto.randomUUID ? crypto.randomUUID() : String(Math.random());
  uploads.set(key, { name: file.name, progress: 0 });
  rerenderHomeIfVisible();

  const xhr = new XMLHttpRequest();
  xhr.open("POST", `/api/videos?filename=${encodeURIComponent(file.name)}&visual=${visualPref()}`);
  xhr.setRequestHeader("Content-Type", "application/octet-stream");
  xhr.upload.onprogress = (e) => {
    if (e.lengthComputable) uploads.get(key).progress = e.loaded / e.total;
  };
  xhr.onload = () => {
    uploads.delete(key);
    if (xhr.status >= 200 && xhr.status < 300) {
      const v = JSON.parse(xhr.responseText);
      toast(v.status === "ready" ? `“${file.name}” was already indexed. Ready to search.`
                                 : `Uploaded “${file.name}”. Processing has started.`);
    } else {
      let msg = xhr.statusText;
      try { msg = JSON.parse(xhr.responseText).detail; } catch { /* ignore */ }
      toast(`Upload failed: ${msg}`, true);
    }
    rerenderHomeIfVisible();
  };
  xhr.onerror = () => { uploads.delete(key); toast(`Upload of “${file.name}” failed.`, true); rerenderHomeIfVisible(); };
  xhr.send(file);
}

function rerenderHomeIfVisible() {
  if (parseHash().path === "/") {
    const list = app.querySelector(".library"), count = app.querySelector(".section-head span");
    if (list) refreshLibrary(list, count, viewToken);
  }
}

