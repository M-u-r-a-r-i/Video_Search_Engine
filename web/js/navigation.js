// Shared navigation state; views do not import the router.
export const app = document.getElementById("app");
export let viewToken = 0;
let renderRoute;
export function beginView() { return ++viewToken; }
export function setRouteRenderer(renderer) { renderRoute = renderer; }
export function refreshRoute() { renderRoute(); }

export function parseHash() {
  const raw = location.hash.replace(/^#/, "") || "/";
  const [path, query = ""] = raw.split("?");
  return { path, params: new URLSearchParams(query) };
}

export function setHashParams(path, params) {
  const q = params.toString();
  history.replaceState(null, "", `#${path}${q ? "?" + q : ""}`);
}

export function setSearchQuery(path, query, { preserveTime = false } = {}) {
  const params = parseHash().params;
  params.set("q", query);
  if (!preserveTime) params.delete("t");
  setHashParams(path, params);
}

