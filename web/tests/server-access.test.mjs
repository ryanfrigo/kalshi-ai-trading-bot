import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { PREVIEW } from "../lib/quickstart.ts";

const source = name => readFileSync(new URL("../" + name, import.meta.url), "utf8");
const profiles = () => JSON.parse(source("lib/server-access.json"));
const groups = id => Object.fromEntries(profiles()[id].tools.map(t => [t.name, t.access]));

test("the lab opens first and covers exactly the four fictional calls", () => {
  assert.deepEqual(Object.keys(profiles()), ["lab", "review", "trading"]);
  assert.equal(profiles().lab.command, "kalshi-lab-mcp");
  assert.deepEqual(Object.keys(groups("lab")).sort(), Object.keys(JSON.parse(source("lib/lab-cases.json"))).sort());
  assert.ok(Object.values(groups("lab")).every(access => access === "example"));
});

test("the review server is distinct from both the offline lab and the account operator", () => {
  assert.equal(profiles().review.command, "kalshi-review-mcp");
  assert.deepEqual(groups("review"), {quote: "offline", checkup: "check"});
  assert.match(profiles().review.advice, /codes/);
  assert.match(profiles().review.advice, /account/);
});

test("every trading tool has an explicit access class, including both local writers", () => {
  assert.equal(profiles().trading.command, "kalshi-mcp");
  assert.deepEqual(groups("trading"), {
    brief: "private", status: "private", edge: "private", policy: "private",
    scores: "records", history: "records", hunt: "market", settle: "append",
    learnings: "update", trade: "order", close: "order",
  });
  assert.match(profiles().trading.advice, /confirm=true/);
  for (const p of Object.values(profiles())) {
    assert.equal(p.tools.length, new Set(p.tools.map(t => t.name)).size);
    for (const tool of p.tools) {
      assert.ok(tool.note.length > 12 && tool.note.length <= 110);
      assert.doesNotMatch(tool.note, /https?:|[<>]|api[_-]?key|password|command=/i);
    }
  }
});

test("server comparison is local, has a reviewed source, and offers no executable client setup", () => {
  const component = source("app/lab/Access.tsx");
  assert.match(source("app/lab/page.tsx"), /<Access \/>/);
  assert.match(component, /id="access"/);
  assert.match(component, /PREVIEW/);
  assert.match(component, /docs\/MCP\.md/);
  assert.ok(source("scripts/check-access.py").includes(PREVIEW));
  assert.doesNotMatch(component, /fetch\(|clipboard|sendBeacon|<form|<textarea|dangerouslySetInnerHTML|Storage|\.env|NEXT_PUBLIC/);
  assert.match(component, /type="radio"/);
  assert.match(component, /model provider/);
});
