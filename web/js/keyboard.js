export function installKeyboardShortcuts() {
  document.addEventListener("keydown", (e) => {
    const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement?.tagName);
    if (e.key === "/" && !typing) {
      const input = document.querySelector(".search-input");
      if (input && !input.disabled) { e.preventDefault(); input.focus(); input.select(); }
    } else if (e.key === "Escape" && typing) {
      document.activeElement.blur();
    }
  });
}
