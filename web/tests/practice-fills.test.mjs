import assert from "node:assert/strict";
import test from "node:test";
import { explainFills, fillsCsv } from "./practice-exports.mjs";
import { practice } from "../lib/practice.ts";
import { PREVIEW } from "../lib/quickstart.ts";
import book from "../lib/practice-fills.json" with { type: "json" };

test("separate price and fees even when the same 80 contracts settle", () => {
  const { rows, ...change } = explainFills(6, 1);
  assert.deepEqual(change, {
    quantity: 0, price: -1, fees: -1, change: -2, later: 11, repriced: 10, reduced: 0,
  });
  const first = rows.find(r => r.full.price !== r.shown.price);
  assert.deepEqual(first, {
    market: 3, payout: 0,
    full: { day: 9, price: 55, count: 1, fee: 2, net: -57 },
    shown: { day: 11, price: 54, count: 1, fee: 2, net: -56 },
    quantity: 0, price: 1, fees: 0, change: 1,
  });
});

test("quantity first at the original price, then price on the displayed quantity", () => {
  const { rows, ...change } = explainFills(6, 10);
  assert.deepEqual(change, {
    quantity: 3568, price: 7, fees: 389, change: 3964, later: 11, repriced: 10, reduced: 51,
  });
  assert.equal(rows[2].quantity, 495);
  assert.equal(rows[2].price, 1);
  assert.equal(rows[2].fees, 16);
  assert.equal(rows[2].change, 512);
  assert.equal(rows[2].full.net, -568);
  assert.equal(rows[2].shown.net, -56);
});

test("9,600 individual receipts agree with the 120 installed Python summaries", () => {
  assert.equal(book.source, "fictional");
  assert.equal(book.revision, PREVIEW);
  assert.deepEqual(book.runs.map(r => [r.seed, r.count]), [1, 2, 3, 4, 5, 6].map(n => [n, 10]));
  for (let seed = 1; seed <= 6; seed++) for (let n = 1; n <= 10; n++) {
    const totals = practice(seed, n);
    const { rows, ...delta } = explainFills(seed, n);
    assert.equal(rows.length, 80);
    for (const [i, order] of rows.entries()) {
      assert.equal(order.market, i + 1);
      assert.ok([0, 100].includes(order.payout));
      assert.ok(order.full.day <= order.shown.day);
      assert.ok(order.shown.count > 0 && order.shown.count <= n && order.full.count === n);
      assert.equal(order.change, order.quantity + order.price + order.fees);
      assert.equal(order.change, order.shown.net - order.full.net);
      for (const r of [order.full, order.shown]) {
        assert.ok(Object.values(r).every(Number.isSafeInteger));
        assert.equal(r.net, r.count * (order.payout - r.price) - r.fee);
      }
    }
    const sum = fn => rows.reduce((a, r) => a + fn(r), 0);
    for (const side of ["full", "shown"]) {
      assert.equal(sum(r => r[side].count), totals[side].contracts);
      assert.equal(sum(r => r[side].fee), totals[side].fees);
      assert.equal(sum(r => r[side].net), totals[side].net);
    }
    assert.equal(delta.quantity + delta.price + delta.fees, delta.change);
    assert.equal(delta.change, totals.shown.net - totals.full.net);
    assert.ok(delta.later >= delta.repriced && delta.repriced > 0);
    assert.ok(delta.later <= totals.limited);
    assert.equal(delta.reduced, sum(r => Number(r.shown.count < n)));
  }
});

test("CSV includes every market, stable unit labels and only fixed or integer fields", () => {
  const [header, ...records] = fillsCsv(6, 10).trim().split(/\r?\n/);
  assert.equal(header.split(",").length, 19);
  assert.ok(header.includes("settlement_cents_per_contract"));
  assert.ok(header.endsWith("quantity_effect_cents,price_effect_cents,fee_effect_cents,net_change_cents"));
  assert.equal(records.length, 80);
  for (const [i, row] of records.entries()) {
    assert.equal(row.split(",").length, 19);
    assert.ok(row.startsWith("fictional,6,10," + (i + 1) + ","));
    assert.match(row, /^fictional(,-?\d+){18}$/);
  }
  assert.equal(records[2], "fictional,6,10,3,0,9,10,55,18,-568,11,1,54,2,-56,495,1,16,512");
});

test("cannot choose an unknown seed or count for either export", () => {
  for (const input of [[0, 1], [6, 11], [2, 0], [1, 1.5], ["6", 1], [6, "10"]]) {
    assert.throws(() => explainFills(...input), RangeError);
    assert.throws(() => fillsCsv(...input), RangeError);
  }
});
