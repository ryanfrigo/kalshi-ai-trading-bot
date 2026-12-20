import { test } from "node:test";
import assert from "node:assert/strict";
import { quote, evaluate, money, points } from "../lib/quotes.ts";

test("same absolute costs and break-even as the Python quote tool", () => {
  const q = quote(40, 10, "taker", 1);
  assert.equal(q.fee, 17);
  assert.equal(q.breakEven, 42.7);
  assert.equal(q.total, 427);
  assert.equal(q.profit, 573);
  assert.equal(money(q.total), "$4.27");
  assert.equal(quote(10, 3, "taker", 0).breakEven, 10.67);
});

test("exact fees and explicit fee scenarios", () => {
  assert.equal(quote(50, 100, "taker", 0).fee, 175);
  assert.equal(quote(50, 100, "maker", 0).fee, 44);
  assert.equal(quote(50, 100, "none", 0).fee, 0);
  assert.equal(quote(50, 1, "taker", 0).fee, 2);
  assert.equal(quote(90, 1, "taker", 0).breakEven, 91);
});

test("symmetry and cash conservation over all prices and representative sizes", () => {
  for (let p=1; p<=99; p++) {
    for (const n of [1, 3, 10, 100, 317, 10_000, 1_000_000]) {
      for (const mode of ["taker", "maker", "none"]) {
        const q = quote(p, n, mode, 0);
        assert.equal(q.fee, quote(100-p, n, mode, 0).fee);
        assert.equal(q.total + q.profit, n * 100);
        assert.ok(q.breakEven >= q.total / n && q.breakEven - q.total / n < .01);
      }
    }
  }
});

test("a positive gross difference can have a negative expected payoff", () => {
  const r = evaluate(quote(50, 1, "taker", 0), 51, 100_000);
  assert.equal(r.grossPoints, 1);
  assert.equal(r.netPoints, -1);
  assert.equal(r.ev, -1);
  assert.equal(r.stake, 0);
  assert.equal(evaluate(quote(50, 1, "taker", 0), 52, 100_000).stake, 0);
});

test("fee-aware illustrative fraction, stress cases and unaffordable size", () => {
  const q = quote(50, 1, "taker", 0);
  const r = evaluate(q, 64, 100_000);
  assert.equal(r.quarter, 0.0625);
  assert.equal(r.stake, 6250);
  assert.deepEqual(r.scenarios.map(s=>s.ev), [12, 7, 2]);
  assert.equal(evaluate(q, 64, 50).overBudget, true);
  assert.equal(evaluate(q, 2, 50).scenarios[2].probability, 0);
});

test("no stake when a win cannot be profitable", () => {
  for (const extra of [0, 1, 5]) {
    const q = quote(99, 1, "taker", extra);
    assert.equal(evaluate(q, 100, 100_000).quarter, 0);
    assert.ok(q.profit <= 0);
  }
});

test("never show results for invalid inputs", () => {
  for (const p of [-1, 0, .4, 100, 1.23, NaN, Infinity]) assert.equal(quote(p, 1, "taker", 0), null);
  for (const n of [0, 1.2, -1, 1_000_001, NaN]) assert.equal(quote(1, n, "taker", 0), null);
  for (const e of [-1, 6, .5]) assert.equal(quote(1, 1, "taker", e), null);
  assert.equal(quote(40, 10, "invalid", 0), null);
  const q = quote(40, 10, "taker", 0);
  for (const p of [NaN, -1, 100.01, 57.123]) assert.equal(evaluate(q, p, 500), null);
  for (const cash of [0, -1, NaN, .35]) assert.equal(evaluate(q, 50, cash), null);
});

test("floor illustrative stake only once, after exact multiplication", () => {
  const q = quote(10, 1, "none", 0);
  assert.equal(evaluate(q, 16.30, 100_000).stake, 1750);
  assert.equal(evaluate(q, 16.30, 99_999).stake, 1749);
  for (const qty of [1, 97, 1_000_000]) {
    const order = quote(37, qty, "taker", 2);
    for (const bank of [1, 100_000, 9_999_999_999, 10_000_000_000]) {
      for (const pct of [0, 30, 41, 41.01, 50.35, 99.99, 100]) {
        const result = evaluate(order, pct, bank);
        const earnings = BigInt(Math.max(0, Math.round(pct * 100) * qty - 100 * order.total));
        const budget = BigInt(bank) * earnings;
        const unit = BigInt(order.profit) * 400n;
        const stake = BigInt(result.stake);
        assert.ok(stake * unit <= budget && (stake + 1n) * unit > budget);
      }
    }
  }
});

test("small hypothetical advantages and losses remain visible in dollars", () => {
  const q = quote(40, 1, "none", 0);
  assert.equal(money(evaluate(q, 39.99, 100_000).ev), "-$0.0001");
  assert.equal(money(evaluate(q, 40.01, 100_000).ev), "$0.0001");
  assert.equal(money(evaluate(q, 40, 100_000).ev), "$0.00");
  assert.equal(money(1.25), "$0.0125");
  assert.equal(money(3000), "$30.00");
});

test("a nonzero difference never rounds to a signed zero", () => {
  assert.equal(points(0), "0.00");
  assert.equal(points(6.3), "6.30");
  assert.equal(points(6.2599), "6.26");
  assert.equal(points(-0.0025), "-0.0025");
  assert.equal(points(0.00000001), "0.00000001");
  assert.equal(points(-0.00000001), "-0.00000001");
});

test("direct and whole-cent models distinguish a single fill at the same price", () => {
  const direct = quote(40, 10, "taker", 0, "direct");
  assert.equal(money(direct.fee), "$0.168");
  assert.equal(direct.total, 416.8);
  assert.equal(direct.profit, 583.2);
  assert.equal(direct.breakEven, 41.68);
  assert.equal(quote(40, 10, "taker", 0, "cent").fee, 17);
  assert.equal(quote(40, 10, "taker", 0, "invalid"), null);
  assert.equal(quote(1, 1, "maker", 0, "direct").fee, 0.02);
  assert.equal(quote(1, 1, "taker", 0, "direct").fee, 0.07);
  const estimate = evaluate(direct, 41.68, 100_000);
  assert.equal(estimate.ev, 0);
  assert.equal(estimate.stake, 0);
  assert.equal(money(evaluate(direct, 41.67, 100_000).ev), "-$0.001");
  assert.equal(money(evaluate(direct, 41.69, 100_000).ev), "$0.001");
  assert.equal(evaluate(direct, 48, 416).overBudget, true);
  assert.equal(evaluate(direct, 48, 417).overBudget, false);
});

test("single-fill trade fee rounds first to microdollars and then to the balance unit", () => {
  const ceil = (a, b) => (a + b - 1n) / b;
  for (let p = 1; p < 100; p++) {
    for (const n of [1, 3, 10, 50, 100, 778, 12_345, 1_000_000]) {
      for (const [model, bps] of [["taker", 700n], ["maker", 175n], ["none", 0n]]) {
        const trade = ceil(bps * BigInt(n * p * (100 - p)), 100n);
        for (const [rounding, grid] of [["direct", 100n], ["cent", 10_000n]]) {
          const fee = ceil(trade, grid) * grid;
          const q = quote(p, n, model, 2, rounding);
          const cost = BigInt((p + 2) * n) * 10_000n + fee;
          const profit = BigInt(n) * 1_000_000n - cost;
          assert.equal(q.fee, Number(fee) / 10_000);
          assert.equal(q.total, Number(cost) / 10_000);
          assert.equal(q.profit, Number(profit) / 10_000);
          assert.equal(q.breakEven, Number(ceil(cost, BigInt(n) * 100n)) / 100);
          const r = evaluate(q, 74.91, 9_999_999_999);
          const ev = BigInt(n) * 749100n - cost;
          assert.equal(r.ev, Number(ev) / 10_000);
          const stake = ev > 0n ? ev * 9_999_999_999n / (4n * profit) : 0n;
          assert.equal(r.stake, Number(stake));
        }
      }
    }
  }
});
