import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { billingLesson, compareCalls } from "../lib/bill-example.ts";
import { lastCall, planScans } from "../lib/scan-cost.ts";
import { PREVIEW, setupCommands } from "../lib/quickstart.ts";

const fixture = JSON.parse(readFileSync("lib/cost-example.json", "utf8"));
const fromPython = fixture.report;
const call = (id, micros = 7_000) => ({ id, micros });
const example = billingLesson(lastCall.charge);

test("the CLI reports overlapping meters and leaves the invoice unverified", () => {
  const wrapper = planScans({ markets: 20, scans: 12, extraPercent: 25 });
  assert.equal(fixture.revision, PREVIEW);
  assert.deepEqual(fromPython, {
    source: "fictional", status: "different", invoice_verified: false,
    records: { database: "current", gateway: "current", wrapper: "current" },
    amounts: { database: 2.1, gateway: 2.142, wrapper: 2.1 },
    requests: { gateway: 306, wrapper: 300 },
  });
  assert.equal(wrapper.calls, fromPython.requests.wrapper);
  assert.equal(wrapper.dailyMicros / 1e6, fromPython.amounts.database);
  assert.equal(example.gateway.length, fromPython.requests.gateway);
  assert.equal(example.original.expectedMicros / 1e6, fromPython.amounts.gateway);
  assert.equal(example.original.expectedMicros - wrapper.dailyMicros, 42_000);
});

test("two equal totals can hide two unmatched calls and a billed timeout", () => {
  const { original, corrected, gateway } = example;
  assert.equal(original.kind, "review");
  assert.equal(original.expectedMicros, original.billedMicros);
  assert.equal(original.expectedCount, original.billedCount);
  assert.equal(original.matched, 304);
  assert.deepEqual(original.exceptions, [
    { id: "305", issue: "duplicate" }, { id: "306", issue: "missing" },
  ]);
  assert.equal(gateway.find(x=>x.id==="301").reply, "timeout");
  assert.equal(corrected.matched, 306);
  assert.equal(corrected.billedMicros, original.billedMicros);
  assert.equal(corrected.kind, "matched");
  assert.deepEqual(corrected.exceptions, []);
});

test("equal prices and opposite errors cannot cancel each other", () => {
  const result = compareCalls([call("a"),call("b")], [call("b", 6_999), call("a", 7_001)]);
  assert.equal(result.expectedMicros, result.billedMicros);
  assert.equal(result.kind, "review");
  assert.equal(result.matched, 0);
  assert.deepEqual(result.exceptions, [{ id: "a", issue: "amount" },{ id: "b", issue: "amount" }]);
});

test("the match uses exact IDs in both directions, including a real zero charge", () => {
  const calls = [call("A", 0), call("a")];
  assert.equal(compareCalls(calls, [...calls].reverse()).kind, "matched");
  assert.deepEqual(compareCalls(calls, [call("a"), call("other", 0)]).exceptions, [
    { id: "A", issue: "missing" },{ id: "other", issue: "unknown" },
  ]);
  assert.equal(compareCalls([call("a"),call("a")], [call("a"),call("a")]).kind, "review");
  assert.equal(compareCalls([call("a"),call("a")], [call("a")]).matched, 0);
  assert.equal(compareCalls([], []).kind, "empty");
  assert.equal(compareCalls([], [call("a")]).kind, "review");
  assert.equal(compareCalls([call("a")], []).kind, "review");
});

test("ambiguous IDs and unsafe amounts cannot sneak into the arithmetic", () => {
  for (const bad of [call(""),call(" a"),call("a "),call(123),call("a", -1),
    call("a", "7"),call("a", NaN),call("a", 0.01),call("a", Infinity),
    call("a", Number.MAX_SAFE_INTEGER)]) {
    for (const rows of [[[bad,call("b")],[]],[[],[bad,call("b")]]]) {
      assert.throws(()=>compareCalls(...rows));
    }
  }
});

test("the two installers use the cost demo and never a private path", () => {
  for (const os of ["unix", "windows"]) {
    const steps = setupCommands(os, {kind:"costs"});
    assert.deepEqual(steps.slice(0,2),setupCommands(os,{kind:"demo",seed:1}).slice(0,2));
    assert.equal(steps[2], (os==="unix" ? ".venv/bin/" : ".\\.venv\\Scripts\\") + "kalshi-bot costs --demo --json");
    assert.equal(steps.length,3);
  }
});
