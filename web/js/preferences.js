export function visualPref() {
  try { return localStorage.getItem("videorag.visual") === "1"; } catch { return false; }
}
export function setVisualPref(on) {
  try { localStorage.setItem("videorag.visual", on ? "1" : "0"); } catch { /* storage unavailable */ }
}

