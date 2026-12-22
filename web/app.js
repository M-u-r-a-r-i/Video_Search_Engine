// Application bootstrap. Native ES modules; no build step.
import { route } from "./js/router.js";
import { setRouteRenderer } from "./js/navigation.js";
import { installKeyboardShortcuts } from "./js/keyboard.js";

setRouteRenderer(route);
window.addEventListener("hashchange", route);
installKeyboardShortcuts();
route();
