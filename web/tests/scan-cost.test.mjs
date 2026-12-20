import test from "node:test";
import assert from "node:assert/strict";
import { planScans, replayBill, replayBillUrl } from "../lib/scan-cost.ts";

const sample = { markets: 20, scans: 12, extraPercent: 0 };

test("the chapter example includes every request, even without an order", () => {
  const result = planScans(sample);
  assert.equal(result.calls, 240);
  assert.equal(result.dailyMicros, 1_680_000);
  assert.equal(result.weeklyMicros, 11_760_000);
  assert.equal(result.balanceMicros, 320_000);
  assert.equal(result.extraCalls, 0);
  assert.equal(result.scansWithinBudget, 14);
});

test("a quarter more attempts exceeds the illustrative daily budget", () => {
  const result = planScans({ ...sample, extraPercent: 25 });
  assert.equal(result.calls, 300);
  assert.equal(result.extraCalls, 60);
  assert.equal(result.weeklyMicros, 14_700_000);
  assert.equal(result.balanceMicros, -100_000);
  assert.equal(result.scansWithinBudget, 11);
  assert.equal(planScans({ ...sample, extraPercent: 100 }).dailyMicros, 3_360_000);
});

test("round whole extra requests up and detect sub-cent overruns before formatting", () => {
  const small = planScans({ markets: 1, scans: 1, extraPercent: 1 });
  assert.equal(small.calls, 2);
  assert.equal(small.dailyMicros, 14_000);
  assert.equal(planScans({ ...sample, extraPercent: 19 }).balanceMicros, -2_000);
});

test("bound hypothetical inputs and never treat invalid values as free", () => {
  for (const input of [
    { markets: 0 }, { markets: 81 }, { scans: -1 }, { scans: 49 },
    { extraPercent: -1 }, { extraPercent: 101 }, { markets: "3" },
    { scans: NaN }, { scans: true }, { markets: 3.3 }, { extraPercent: Infinity },
  ]) {
    assert.throws(() => planScans({ ...sample, ...input }), RangeError);
  }
});

test("the suggested number of complete scans fits and the next one would exceed $2", () => {
  for (const markets of [1, 7, 20, 47, 80]) {
    for (const extraPercent of [0, 1, 25, 33, 50, 90, 100]) {
      const { scansWithinBudget: n } = planScans({ markets, scans: 6, extraPercent });
      const cost = (scans) => (markets * scans + Math.ceil(markets * scans * extraPercent / 100)) * 7;
      assert.ok(cost(n) <= 2000 && cost(n+1) > 2000);
    }
  }
});

test("the planner reproduces all 25 replay bills in the browser and offline", () => {
  for (let n = 0; n <= 24; n++) {
    const href = replayBillUrl(n);
    assert.equal(href, "/guide/sample#replay-bill-" + n);
    for (const hash of ["#" + href, href.slice(href.indexOf("#"))]) {
      const plan = replayBill(hash);
      assert.deepEqual(plan, { markets: 20, scans: n, extraPercent: 19 });
      const charge = planScans(plan);
      const calls = Math.ceil(20 * n * 119 / 100);
      assert.equal(charge.dailyMicros, 7000 * calls);
      assert.equal(charge.weeklyMicros, 49000 * calls);
      assert.equal(charge.scansWithinBudget, 11);
    }
  }
});

test("only a fixed example can preload the planner", () => {
  for (const input of ["00", "010", "25", "-1", "1.0", "2x", "2#planner", "1\n", "2?x", "%31", "", "+1"]) {
    assert.equal(replayBill("#replay-bill-" + input), null);
    assert.equal(replayBill("#/guide/sample#replay-bill-" + input), null);
  }
  for (const hash of ["", "#planner", "#last-call", "#/other#replay-bill-2", "#user#replay-bill-3"]) {
    assert.equal(replayBill(hash), null);
  }
  for (const n of [null, "1", true, -1, 25, 2.1, Infinity, NaN, {}, ["2"]]) {
    assert.throws(() => replayBillUrl(n), RangeError);
  }
});
