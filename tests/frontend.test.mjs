// Node-only checks for native ES module boundaries; no npm dependencies.
// Run: node --experimental-vm-modules --test tests/frontend.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import vm from "node:vm";

test("frontend bootstrap links every local module and named export", async () => {
  const context = vm.createContext({});
  const cache = new Map();
  async function load(url) {
    if (!cache.has(url.href)) {
      cache.set(url.href, readFile(url, "utf8").then(source => new vm.SourceTextModule(source, {
        context, identifier: url.href,
      })));
    }
    return cache.get(url.href);
  }
  const entry = await load(new URL("../web/app.js", import.meta.url));
  await entry.link((specifier, parent) => load(new URL(specifier, parent.identifier)));
  assert.equal(entry.status, "linked");
  assert.ok(cache.size > 1);
});

test("API helper handles successful responses, deletion, and validation errors", async () => {
  const source = await readFile(new URL("../web/js/api.js", import.meta.url), "utf8");
  let response;
  const context = vm.createContext({ fetch: async () => response });
  const module = new vm.SourceTextModule(source, { context });
  await module.link(() => { throw new Error("Unexpected dependency"); });
  await module.evaluate();
  response = { ok: true, status: 200, json: async () => ({ results: [] }) };
  assert.deepEqual(await module.namespace.api("/search"), { results: [] });
  response = { ok: true, status: 204 };
  assert.equal(await module.namespace.api("/video", { method: "DELETE" }), null);
  response = { ok: false, status: 409, json: async () => ({ detail: "Still processing" }) };
  await assert.rejects(module.namespace.api("/search"), /Still processing/);
});

test("navigation preserves encoded query parameters and invalidates old views", async () => {
  const source = await readFile(new URL("../web/js/navigation.js", import.meta.url), "utf8");
  let replaced;
  const context = vm.createContext({
    document: { getElementById: () => ({}) }, URLSearchParams,
    location: { hash: "#/v/0123456789abcdef?q=why%3F&t=29" },
    history: { replaceState: (_state, _title, url) => { replaced = url; } },
  });
  const module = new vm.SourceTextModule(source, { context });
  await module.link(() => { throw new Error("Unexpected dependency"); });
  await module.evaluate();
  const nav = module.namespace;
  const { path, params } = nav.parseHash();
  assert.equal(path, "/v/0123456789abcdef");
  assert.equal(params.get("q"), "why?");
  nav.setHashParams(path, params);
  assert.equal(replaced, "#/v/0123456789abcdef?q=why%3F&t=29");
  nav.setSearchQuery(path, "why?", { preserveTime: true });
  assert.equal(replaced, "#/v/0123456789abcdef?q=why%3F&t=29");
  nav.setSearchQuery(path, "new topic");
  assert.equal(replaced, "#/v/0123456789abcdef?q=new+topic");
  const previous = nav.beginView();
  assert.equal(nav.beginView(), previous + 1);
  assert.equal(nav.viewToken, previous + 1);
  let renders = 0;
  nav.setRouteRenderer(() => { renders += 1; });
  nav.refreshRoute();
  assert.equal(renders, 1);
});
