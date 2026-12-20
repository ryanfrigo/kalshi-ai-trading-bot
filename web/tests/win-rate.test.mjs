import { test } from "node:test";
import assert from "node:assert/strict";
import { tenTrades, receiptsCsv } from "../lib/quotes.ts";

test("nine wins stay fixed while the sign changes at the thirteenth contract", () => {
  for (const [size, result] of [[1, 48000], [12, 2100], [13, -2000], [20, -31200], [50, -156200]]) {
    const data = tenTrades(size, "taker", "cent", 1);
    assert.equal(data.net, result);
    assert.equal(data.winCount, 9);
    assert.equal(data.firstLoss, 13);
    assert.equal(data.withoutBest, result - 5800);
    assert.equal(data.events, 10);
    assert.equal(data.wins, 52200);
  }
  assert.equal(tenTrades(20, "taker", "direct", 1).net, -30872);
  assert.equal(tenTrades(13, "none", "cent", 1).net, 2000);
  assert.equal(tenTrades(13, "none", "cent", 1).firstLoss, 14);
});

test("grouping related markets changes concentration alone", () => {
  for (const model of ["taker", "maker", "none"]) {
    for (const precision of ["cent", "direct"]) {
      for (let size=1; size<=50; size++) {
        const separate = tenTrades(size, model, precision, 1);
        const grouped = tenTrades(size, model, precision, 3);
        assert.equal(grouped.net, separate.net);
        assert.equal(grouped.events, 4);
        assert.equal(grouped.withoutBest, grouped.net - grouped.wins / 3);
        assert.equal(grouped.net, 90000 - (size + 9) * 4000 - grouped.fees);
        assert.equal(grouped.net, grouped.rows.reduce((s,r) => s + r.net, 0));
        assert.equal(grouped.rows.at(-1).total, grouped.net);
        assert.equal(grouped.net < 0, size >= grouped.firstLoss);
      }
    }
  }
});

test("a plain CSV explains the full result without a rounding gap", () => {
  const example = tenTrades(20, "taker", "direct", 3);
  const [header, ...lines] = receiptsCsv(example).trimEnd().split(/\r?\n/);
  assert.equal(header, "trade,event,contracts,price_usd,cost_usd,fee_usd,payout_usd,net_usd,running_net_usd");
  assert.equal(lines.length, 10);
  assert.equal(lines[0], "1,1,1,0.4000,0.4000,0.0168,1.0000,0.5832,0.5832");
  assert.equal(lines.at(-1), "10,4,20,0.4000,8.0000,0.3360,0.0000,-8.3360,-3.0872");
  for(const line of lines) assert.match(line, /^[\d.,-]+$/);
});

test("unsupported assumptions cannot produce an example", () => {
  for (const size of [-1,0,0.1,51, "1", Infinity, NaN]) {
    assert.throws(() => tenTrades(size, "taker", "direct", 1));
  }
  for (const group of [-1, 0, 2, 4, "1", null]) {
    assert.throws(() => tenTrades(20, "taker", "direct", group));
  }
  assert.throws(() => tenTrades(20, "other", "direct", 1));
  assert.throws(() => tenTrades(20, "taker", "other", 1));
});
