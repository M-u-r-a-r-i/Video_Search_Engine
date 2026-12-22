import { app, beginView, parseHash } from "./navigation.js";
import { renderHome } from "./views/library.js";
import { renderLecture } from "./views/lecture.js";

export function route() {
  const token = beginView();
  const { path, params } = parseHash();
  const m = path.match(/^\/v\/([0-9a-f]{16})$/);
  app.replaceChildren();
  window.scrollTo(0, 0);
  if (m) renderLecture(m[1], params, token);
  else renderHome(token);
}


