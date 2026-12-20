import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { PREVIEW } from "../lib/quickstart.ts";
import { searchSite } from "../lib/find.ts";
import { localHref } from "../scripts/offline/links.ts";

const source = path => readFileSync(new URL("../" + path, import.meta.url), "utf8");

test("the six crash points contain only the reviewed observations", () => {
  const data = JSON.parse(source("lib/restart.json"));
  assert.deepEqual(data, {
    revision: PREVIEW,
    checked: ["buy", "sell"],
    steps: [
      { point: "intent", indexed: false, received: false, acknowledged: false },
      { point: "index", indexed: true, received: false, acknowledged: false },
      { point: "before_attempt", indexed: true, received: false, acknowledged: false },
      { point: "after_attempt", indexed: true, received: true, acknowledged: false },
      { point: "before_replace", indexed: true, received: true, acknowledged: false },
      { point: "after_replace", indexed: true, received: true, acknowledged: true },
    ],
  });
});

test("search, order recovery and the offline router lead to the crash exercise", () => {
  const path = "/reference/restart";
  for (const phrase of ["crash", "restart", "crash test", "retry an order", "did it send"]) {
    assert.equal(searchSite(phrase, [], {})[0]?.href, path, phrase);
  }
  assert.equal(searchSite("order timeout", [], {})[0]?.href, "/reference/checkup#journal");
  assert.equal(localHref(path, "#/reference/checkup#journal"), "#" + path);
  assert.ok(source("app/reference/checkup/Recovery.tsx").includes(path));
  assert.ok(source("app/sitemap.ts").includes(path));
  assert.ok(source("scripts/offline/index.tsx").includes("@/app" + path + "/page"));
  assert.ok(source("app/reference/restart/page.tsx").includes('canonical: "' + path + '"'));
});
